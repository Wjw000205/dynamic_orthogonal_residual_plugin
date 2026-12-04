"""Two fixed-geometry fitted arms. Each complete best bundle is reusable independently of scoring."""
import subprocess
from pathlib import Path
from dataclasses import asdict
import torch

from component_v06 import COORDINATE_READOUT,PRIVATE_READOUT,WIDE_READOUT,ComponentPlugin
from diagnose_independence import OUT,SEEDS,baseline
from evaluate_v04 import digest
from evaluate_v06 import select_and_export
from experiment import DEVICE
from factorial_v02 import generate
from fit_cap1_control import frozen
from native import sha,write
from adapt_v05 import read
from study_v02 import tensor_hash
from train_v06 import train,source,cache,clock,losses

ARMS={"private":(PRIVATE_READOUT,64),"wide":(WIDE_READOUT,243)}


def folder(seed,arm):
    return OUT/"runs"/str(seed)/arm


def fit(seed):
    parent,source_sha=source(seed)
    base,path=baseline(seed)
    shared=torch.load(path.with_name("best.pt"),map_location="cpu",weights_only=True)["training"]
    ident=read(Path(f"reports_cap1_control/runs/{seed}/cap1_fixed/matching.json"))
    assert ident["source_sha"]==source_sha and shared["sources"]["source_selection"]==parent.selection["id"]
    data=generate(4,seed,"core")[0]
    samples={s:digest(*d[0].tensors) for s,d in data.items()}
    assert samples==shared["sources"]["samples"]==ident["samples"]
    start=clock()
    packed={s:cache(base,data[s][0]) for s in ("fit","select")}
    cache_time=clock()-start
    encoded={s:digest(*v) for s,v in packed.items()}
    assert encoded==ident["encoded_hashes"]
    torch.manual_seed(seed+6000)
    start_model=ComponentPlugin.from_legacy(parent,6,version=COORDINATE_READOUT)
    assert tensor_hash(start_model.predictor)==shared["initial_shared"]
    expected=frozen(base)
    for arm,(version,width) in ARMS.items():
        root=folder(seed,arm)
        torch.manual_seed(seed+6000)
        p=ComponentPlugin.from_legacy(parent,6,version=version,hidden_width=width)
        if arm=="private":
            for net in p.predictor.values():
                net.load_state_dict(start_model.predictor.state_dict())
                assert tensor_hash(net)==shared["initial_shared"]
        assert frozen(p)==expected
        count=sum(v.numel() for v in p.predictor.parameters())
        assert count==(351744 if arm=="private" else 352542)
        best=root/"best.pt"
        sources=dict(head=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
            code={name:sha(Path(name)) for name in ("component_v06.py","fit_independence.py","train_v06.py","verify_v06.py","plugin.py","factorial_v02.py")},
            protocol_sha=sha(OUT/"protocol.md"),samples=samples,encoded_hashes=encoded,cache_seconds=cache_time,
            source_sha=source_sha,baseline_selected_sha=sha(path),source_selection=parent.selection["id"],
            frozen=expected,spec=asdict(p.spec),initial=tensor_hash(p.predictor),
            initialization="copies of seed+6000 untrained shared weights" if arm=="private" else "seed+6000",
            environment=dict(torch=str(torch.__version__),cuda=torch.version.cuda,device=torch.cuda.get_device_name() if DEVICE.type=="cuda" else "cpu"))
        if not best.exists():
            write(root/"start.json",sources)
            train(p,packed["fit"],packed["select"],seed,6,sources,train_rotations=False,destination=root)
        saved=torch.load(best,map_location="cpu",weights_only=True)
        assert sha(best)==read(root/"receipt.json")["best_sha"]
        rec=saved["training"]
        for key in ("code","protocol_sha","samples","encoded_hashes","source_sha","baseline_selected_sha","initial"):
            assert sources[key]==rec["sources"][key],key
        assert rec["steps"]==shared["steps"]==2400 and rec["batch_order"]==shared["batch_order"]
        assert rec["initial_shared"]==sources["initial"] and rec["optimizer_participating_parameters"]==count
        assert not any(rec["state_updates"]) and not rec["train_rotations"]
        assert len(rec["trace"])==101 and rec["best_epoch"]==min(rec["trace"],key=lambda x:x["select_raw_mse"])["epoch"]
        p=ComponentPlugin.restore(saved["model"]).to(DEVICE)
        assert frozen(p)==expected and all(not a.any() for a in p.rotations)
        assert abs(losses(p,packed["select"])[:,1].mean()-rec["best_select"])<=5e-6
        selected=root/"selected.pt"
        if not selected.exists():
            bound,elapsed=select_and_export(p,packed["select"],data["select"][0],selected)
            write(root/"selection.json",dict(sha=sha(selected),best_sha=sha(best),selection=bound.selection,seconds=elapsed))
        receipt=read(root/"selection.json")
        bound=ComponentPlugin.load(selected)
        assert receipt["sha"]==sha(selected) and receipt["selection"]==bound.selection and p.dependency_id()==bound.dependency_id()
        print(seed,arm,rec["steps"],rec["best_epoch"],flush=True)


if __name__=="__main__":
    for seed in SEEDS:
        fit(seed)
