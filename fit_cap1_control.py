"""Match each CAP1 to the archived fixed control, then use the unchanged v06 trainer."""
import hashlib
from dataclasses import asdict

import numpy as np
import torch

from audit_cap1_control import BASE, HISTORY, OUT, SEEDS, dest, load_best, pinned, read, sha, write
from component_v06 import COORDINATE_READOUT, ComponentPlugin
from evaluate_v04 import digest
from evaluate_v06 import select_and_export
from experiment import DEVICE
from factorial_v02 import generate
from study_v02 import tensor_hash
from train_v06 import cache, clock, folder as legacy_folder, losses, predictions, source, train
from pathlib import Path


def frozen(p):
    return dict(encoder=tensor_hash(p.experts), router=digest(p.mean,p.std,p.centers,p.nproto,p.cutoff),
                union=digest(p.union), support=digest(p.support,p.block_support), owner=digest(p.owner),
                fallback=[p.cfg.min_support,p.frame_policy], ranks=list(p.ranks), meta=p.meta, config=asdict(p.cfg))


def batch_hash(seed, n):
    schedule = hashlib.sha256()
    generator = torch.Generator().manual_seed(seed+6100)
    for _ in range(100):
        schedule.update(torch.randperm(n,generator=generator).numpy().tobytes())
    return schedule.hexdigest()


def match(seed):
    root = dest(seed)
    parent, parent_sha = source(seed)
    fixed_dir = HISTORY / "runs" / str(seed) / "fixed"
    fixed = ComponentPlugin.load(fixed_dir / "selected.pt").to(DEVICE)
    record = load_best(fixed_dir / "best.pt")["training"]
    ident = record["sources"]
    assert parent_sha == ident["source_sha"] and parent.selection["id"] == ident["source_selection"]
    assert ident["protocol_sha"] == sha(HISTORY / "protocol.md")
    hist = legacy_folder(seed,6) / "best.pt"
    assert sha(hist) == read(hist.with_name("receipt.json"))["best_sha"]
    original = load_best(hist)["training"]
    data = generate(4,seed,"core")[0]
    samples = {k:digest(*d[0].tensors) for k,d in data.items()}
    assert samples == ident["samples"] == original["sources"]["samples"]
    torch.manual_seed(seed+6000)
    p = ComponentPlugin.from_legacy(parent,cap=1,max_components=8,version=COORDINATE_READOUT)
    torch.manual_seed(seed+6000)
    control = ComponentPlugin.from_legacy(parent,cap=6,max_components=8,version=COORDINATE_READOUT)
    assert tensor_hash(p.predictor) == tensor_hash(control.predictor) == record["initial_shared"]
    before = frozen(p)
    assert all(v == frozen(fixed)[k] for k,v in before.items() if k != "owner")
    assert all(r == 8 and (p.owner[j,:r] == 0).all() for j,r in enumerate(p.ranks))
    assert not any(a.any() for a in p.rotations) and not any(v.requires_grad for v in p.experts.parameters())
    assert p.h == 16 and p.spec.max_components == 8 and sum(v.numel() for v in p.predictor.parameters()) == 58624
    t = clock()
    packed = {k:cache(p,data[k][0]) for k in ("fit","select")}
    seconds = clock()-t
    encoded = {k:digest(*v) for k,v in packed.items()}
    assert encoded == original["sources"]["encoded_hashes"]
    for v in packed.values():
        assert v[0].shape[-1] == 96 and v[1].shape[-1] == 4
        for model in (p,control):
            with torch.no_grad():
                slots = torch.unique(model.owner[model.owner>=0])
                for ids in torch.arange(len(v[0]),device=DEVICE).split(64):
                    assert torch.equal(predictions(model,v,ids,slots)[0], v[-2][ids])
    schedule = batch_hash(seed,len(packed["fit"][0]))
    assert schedule == record["batch_order"] == original["batch_order"]
    identity = dict(source_sha=parent_sha,source_selection=parent.selection["id"],samples=samples,
                    encoded_hashes=encoded,encoding_cache_seconds=seconds,initial_shared=record["initial_shared"],
                    batch_order=schedule,protocol_sha=sha(OUT/"protocol.md"),code=BASE,
                    code_sha={f:sha(Path(f)) for f in ("fit_cap1_control.py","train_v06.py","component_v06.py",
                                                       "verify_v06.py","factorial_v02.py","evaluate_v06.py")},
                    version=COORDINATE_READOUT,rank_plan=[[8,0,0,0,0,0,0,0] for _ in p.ranks],
                    owner=p.owner.tolist(),frozen=before,cap6_selected=sha(fixed_dir/"selected.pt"))
    return p, data["select"][0], packed, identity


def run(seed):
    p, ds, packed, identity = match(seed)
    root = dest(seed)
    best_path = root / "best.pt"
    if not best_path.exists():
        write(root / "matching.json",identity)
        write(root / "attempt.json",dict(status="STARTED",step_count_if_interrupted="unknown"))
        train(p,packed["fit"],packed["select"],seed,1,identity,train_rotations=False,destination=root)
    saved = load_best(best_path)
    rec = saved["training"]
    if not (root / "receipt.json").exists():
        # Atomic bundle includes all 101 records, even if receipt export was interrupted.
        assert len(rec["trace"]) == 101 and rec["steps"] == 2400
        write(root / "receipt.json",dict(status="RECOVERED_EXPORT",best_sha=sha(best_path),atomic_export_seconds="unknown"))
    assert sha(best_path) == read(root/"receipt.json")["best_sha"]
    assert rec["steps"] == 2400 and rec["epochs"] == 100 and not any(rec["state_updates"]) and not rec["train_rotations"]
    assert rec["optimizer_participating_parameters"] == rec["shared_parameters"] == 58624
    assert rec["cap"] == 1 and rec["initial_shared"] == identity["initial_shared"] and rec["batch_order"] == identity["batch_order"]
    assert all(rec["sources"][k] == identity[k] for k in identity if k not in ("encoding_cache_seconds","code_sha"))
    assert [r["epoch"] for r in rec["trace"]] == list(range(101))
    best = min(rec["trace"],key=lambda r:r["select_raw_mse"])
    assert (best["epoch"],best["select_raw_mse"]) == (rec["best_epoch"],rec["best_select"])
    model = ComponentPlugin.restore(saved["model"]).to(DEVICE)
    assert model.selection is None and frozen(model) == identity["frozen"] and not any(a.any() for a in model.rotations)
    assert abs(losses(model,packed["select"])[:,1].mean()-rec["best_select"]) <= 5e-6
    selected = root / "selected.pt"
    if selected.exists():
        bound = ComponentPlugin.load(selected)
        elapsed = read(root/"selection.json")["selection_export_s"] if (root/"selection.json").exists() else "unknown"
    else:
        bound, elapsed = select_and_export(model,packed["select"],ds,selected)
    assert bound.selection["dependencies"] == model.dependency_id()
    assert bound.selection["id"] != identity["source_selection"] and bound.selection["n"] == 512
    receipt = dict(selected_sha=sha(selected),best_sha=sha(best_path),selection=bound.selection,
                   best_epoch=best["epoch"],selection_export_s=elapsed)
    if (root/"selection.json").exists():
        assert receipt == read(root/"selection.json")
    else:
        write(root/"selection.json", receipt)
    write(root/"attempt.json",dict(status="COMPLETED",steps=rec["steps"],training_invocations=1))
    print(seed, best["epoch"], bound.gate(), flush=True)


if __name__ == "__main__":
    cfg = read(OUT / "resolved_configs.json")
    assert cfg["protocol_sha"] == sha(OUT/"protocol.md") and cfg["baseline"] == BASE
    failures = {}
    for seed in SEEDS:
        try:
            run(seed)
        except Exception as exc:
            import traceback
            traceback.print_exc()
            failures[seed] = dict(status="BLOCKED_SOURCE" if isinstance(exc,FileNotFoundError) else "BLOCKED_MATCHING",
                                  error=traceback.format_exc())
            write(dest(seed)/"failure.json",failures[seed])
    if failures:
        raise SystemExit(1)

