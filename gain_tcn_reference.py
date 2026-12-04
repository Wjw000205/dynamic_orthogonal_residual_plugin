"""Replay the historical level/shape TCN on the new rolling Weather folds."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from audit_split_partitions import build, fit_one, geometry, partition, select
from gain_data import PLAN, ROOT, Timeline
from native import sha, write
from oci_runtime import Model
from oci_study import DEVICE, read, sync
from train_weather_split import anchor_path
from weather_roll_data import encoded, locked


DEST = ROOT / "tcn"
ARM = "level_tcn"
LOCK = DEST / "training_lock.json"
METRICS = ["mse", "mae", "no_rain_mse", "no_rain_mae"]


class WithGeometry:
    """Adapt the common timeline to the frozen-feature cache layout used by fit_one."""

    def __init__(self, timeline):
        self.timeline = timeline

    def batch(self, ids):
        x, b, y = self.timeline.batch(ids)
        return x, b, y, self.timeline.bank(x, b)


def identity(t, fold, seed):
    sources = ["gain_tcn_reference.py", "audit_split_partitions.py", "adaptive_experts.py",
               "weather_roll_data.py", "gain_data.py", "oci_runtime.py"]
    return dict(fold=fold, seed=seed, anchor=sha(anchor_path(seed)), bank=t.identity["bank"],
                timeline=sha(ROOT / "timeline.json"), windows=sha(ROOT / fold / "windows.json"),
                protocol=sha(ROOT / "protocol.json"), code={f:sha(f) for f in sources})


def anchor_for(t,seed):
    anchor = Model.load(anchor_path(seed)).to(DEVICE).eval().requires_grad_(False)
    if (list(anchor.spec.channels)!=t.channels or list(anchor.spec.targets)!=t.channels
            or anchor.spec.bank_sha!=t.identity["bank"]):
        raise ValueError("Frozen encoder schema or bank mismatch")
    return anchor


def train(t,table):
    hashes = {}
    for fold in PLAN["months"]:
        windows = t.windows(fold)
        fit_ids, val_ids = windows["fit"], windows["legacy"]
        for seed in PLAN["seeds"]:
            root = DEST / fold / str(seed)
            root.mkdir(parents=True,exist_ok=True)
            ident = identity(t,fold,seed)
            path = root / (ARM+".pt")
            receipt = path.with_suffix(".json")
            costs = root / "cost.json"
            if not len(val_ids):
                locked(receipt,dict(inputs=ident,fallback="base",reason="empty legacy select"))
            else:
                if not receipt.exists():
                    start = sync()
                    anchor = anchor_for(t,seed)
                    cache = WithGeometry(t)
                    train_pack = encoded(cache,fit_ids,anchor)
                    val_pack = encoded(cache,val_ids,anchor)
                    ready = sync()
                    fit_one(root,ARM,seed,table,train_pack,val_pack,ident)
                    elapsed = sync()
                    write(costs,dict(fit_n=len(fit_ids),legacy_n=len(val_ids),
                                     steps_per_head=6*((len(fit_ids)+15)//16),
                                     encode_seconds=ready-start,fit_select_save_seconds=elapsed-ready))
                    del train_pack,val_pack
                saved = read(receipt)
                if saved["inputs"]!=ident or saved["sha"]!=sha(path):
                    raise ValueError(f"Changed fit inputs or weights at {root}")
                for item in [path,costs]:
                    hashes[item.as_posix()] = sha(item)
            if read(receipt)["inputs"]!=ident:
                raise ValueError(f"Changed inputs at {root}")
            hashes[receipt.as_posix()] = sha(receipt)
        print(fold,"fit complete",flush=True)
    locked(LOCK,dict(arm="legacy_tcn",selection="pair",protocol=sha(ROOT/"protocol.json"),files=hashes))


def errors(pred,y,mask):
    error = pred.double()-y
    restricted = error[:,:,mask]
    return torch.stack((error.square().mean((1,2)),error.abs().mean((1,2)),
                        restricted.square().mean((1,2)),restricted.abs().mean((1,2))),dim=1)


@torch.no_grad()
def score_fold(t,table,fold,seed):
    windows = t.windows(fold)
    root = DEST / fold / str(seed)
    path = root / (ARM+".pt")
    saved = read(path.with_suffix(".json"))
    if saved["inputs"]!=identity(t,fold,seed):
        raise ValueError("Changed timeline, encoder or code")
    net = None
    if "fallback" not in saved:
        anchor = anchor_for(t,seed)
        net = build(ARM,seed).eval()
        net.load_state_dict(torch.load(path,map_location=DEVICE,weights_only=True)["pair"])
        val = encoded(WithGeometry(t),windows["legacy"],anchor)
        replay = select(net,table,val)[:,0].mean()
        np.testing.assert_allclose(replay,saved["curve"][saved["pair_epoch"]]["select"],rtol=2e-6,atol=2e-7)
        del val
    ids = windows["evaluation"]
    mask = [i for i,name in enumerate(t.channels) if name!="rain (mm)"]
    if len(mask)!=20:
        raise ValueError("Expected one rain (mm) channel")
    rows = []
    for i in range(0,len(ids),32):
        x,b,y = t.batch(ids[i:i+32])
        prediction = b.double()
        if net is not None:
            g = geometry(table,t.bank(x,b).state)
            a = net(anchor.encoder(x,b),g).double()
            prediction = prediction+g.columns().double()@a
        rows.append(torch.cat((errors(prediction,y,mask),errors(b,y,mask)),1))
    columns = METRICS+["base_"+k for k in METRICS]
    data = torch.cat(rows).cpu().numpy()
    if not np.isfinite(data).all():
        raise FloatingPointError(f"Non-finite losses {fold} {seed}")
    frame = pd.DataFrame(data,columns=columns)
    frame["fold"] = fold
    frame["seed"] = seed
    frame["origin"] = t.ticks[ids]
    frame["arm"] = "legacy_tcn"
    return frame


def score(t,table,main_lock):
    if not main_lock.is_file() or main_lock.resolve()==LOCK.resolve():
        raise ValueError("Specify the main study's policy lock")
    main_sha = sha(main_lock)
    lock = read(LOCK)
    if lock["protocol"]!=sha(ROOT/"protocol.json"):
        raise ValueError("Changed protocol")
    for path,digest in lock["files"].items():
        if sha(path)!=digest:
            raise ValueError(f"Changed TCN input {path}")
    frames = []
    for fold in PLAN["months"]:
        if not len(t.windows(fold)["evaluation"]):
            continue
        for seed in PLAN["seeds"]:
            frames.append(score_fold(t,table,fold,seed))
        print(fold,"scored",flush=True)
    if sha(main_lock)!=main_sha:
        raise ValueError("Main policy lock changed while scoring")
    panel = pd.concat(frames,ignore_index=True)
    keys = ["fold","seed","origin","arm"]
    if panel.duplicated(keys).any():
        raise ValueError("Duplicate fold/seed/origin")
    out = DEST/"origins.csv.gz"
    panel[keys+METRICS].to_csv(out,index=False,compression=dict(method="gzip",mtime=0,compresslevel=4))
    for k in METRICS:
        panel[k+"_gain"] = panel["base_"+k]-panel[k]
    files = {out.name:sha(out)}
    for name,group in [("by_fold_seed",["fold","seed"]),("by_seed",["seed"]),("summary",["arm"])]:
        cols = METRICS+["base_"+k for k in METRICS]+[k+"_gain" for k in METRICS]
        grouped = panel.groupby(group)
        stats = grouped[cols].mean().join(grouped.origin.nunique().rename("n_origins")).reset_index()
        path = DEST/(name+".csv")
        stats.to_csv(path,index=False)
        files[path.name] = sha(path)
        if name=="by_seed":
            print(stats.to_string(index=False))
    write(DEST/"evaluation.json",dict(main_lock=main_lock.as_posix(),main_sha=main_sha,
                                     training_lock=sha(LOCK),files=files))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    tasks = parser.add_subparsers(dest="task",required=True)
    tasks.add_parser("train")
    tasks.add_parser("score").add_argument("--main-lock",type=Path,required=True)
    args = parser.parse_args()
    t = Timeline()
    table = partition(t.bank,ARM)
    if args.task=="train":
        train(t,table)
    else:
        score(t,table,args.main_lock)


if __name__=="__main__":
    main()
