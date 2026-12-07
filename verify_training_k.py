"""Audit all fresh fits, chronology, archive identities, learning budgets and numerical deltas."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from k_data import ROOT,TASKS,SEEDS,REFERENCE,archive,H
from native import sha,write
from oci_study import read
from soft_policy import FIELDS,support
from train_k import tensors,difference
from train_gain import verify


def check(path,digest):
    if sha(path)!=digest:
        raise ValueError(f"Changed file {path}")


def row(task,fold,seed,windows,old):
    folder=ROOT/task/fold
    dest=folder/str(seed)
    source=old/str(seed)
    fresh=read(dest/"fit.json")
    hist=read(source/"fit.json")
    check(dest/"heads.pt",fresh["heads_sha"])
    check(folder/"ridge.pt",fresh["ridge_sha"])
    check(dest/"calibration.npz",fresh["matrix_sha"])
    check(source/"heads.pt",hist.get("heads_sha",hist.get("heads")))
    check(old/"ridge.pt",hist.get("ridge_sha",hist.get("ridge")))
    matrix=(read(source/"selection.json") if task==REFERENCE else hist)["matrix"]
    check(source/"calibration.npz",matrix)
    check(folder/"windows.json",fresh["identity"]["window"])
    if (fresh["task"],fresh["fold"],fresh["seed"])!=(task,fold,seed):
        raise ValueError("Changed identity")
    stats=fresh["stats"]
    if stats["n_fit"]!=384 or stats["seed"]!=seed:
        raise ValueError("Changed fit support")
    for j,k in enumerate(("mlp","tcn")):
        r=stats[k]
        if (r["init_seed"],r["order_seed"],r["steps"],r["selected_epoch"],len(r["curve"]))!=(
                seed+j,seed+9191,144,6,6):
            raise ValueError("Changed budget")
        for field in ("optimizer","lr","weight_decay","clip_norm","batch","init_seed","order_seed"):
            if r[field]!=hist["stats"][k][field]:
                raise ValueError("Changed hyperparameter")
    p,q=tensors(dest/"heads.pt"),tensors(source/"heads.pt")
    ridge=difference(tensors(folder/"ridge.pt"),tensors(old/"ridge.pt"))
    neural={k:difference(p[k],q[k]) for k in ("mlp","tcn")}
    counts=[support(np.asarray(windows[f"p{i}"])) for i in range(4)]
    with np.load(dest/"calibration.npz") as a,np.load(source/"calibration.npz") as b:
        for v in (a,b):
            np.testing.assert_array_equal(v["support"][:4],counts)
        # Expert slots 0:5 include off and all four ridge models.
        delta={k:np.abs(a[k][:4]-b[k][:4]) for k in FIELDS}
        for v in delta.values():
            if not np.isfinite(v).all() or v.shape[2]!=7:
                raise ValueError("Invalid evidence")
        matrices=[max(float(v[:,:,j].max()) for v in delta.values()) for j in (slice(0,5),5,6)]
    np.testing.assert_allclose([ridge,max(neural.values()),max(matrices)],
        [fresh["parity"][k] for k in ("ridge_max_abs","neural_max_abs","calibration_max_abs")],rtol=0,atol=0)
    return dict(task=task,fold=fold,seed=seed,warm=not bool(windows["evaluation"]),fit_seconds=stats["seconds"],
                calibration_seconds=fresh["calibration_seconds"],support=sum(counts),ridge_weights=ridge,
                mlp_weights=neural["mlp"],tcn_weights=neural["tcn"],
                ridge_moments=matrices[0],mlp_moments=matrices[1],tcn_moments=matrices[2])


def audit(task):
    lock=verify(ROOT/task/"training_lock.json")
    paths=sorted((ROOT/task).glob("*/windows.json"))
    output=[]
    for path in paths:
        fold=path.parent.name
        old=archive(task,fold)
        w=read(path)
        history=read(old/"windows.json")
        expected=history["evaluation"] if fold in lock["folds"] else []
        if w["evaluation"]!=expected or any(w[k]!=history[k] for k in ("fit","p0","p1","p2","p3")):
            raise ValueError("Different origin panel")
        spans=[w[k] for k in ("fit","p0","p1","p2","p3","evaluation") if w[k]]
        if any(max(x)+H>min(y) for x,y in zip(spans,spans[1:])):
            raise ValueError("Temporal overlap")
        output.extend(row(task,fold,seed,w,old) for seed in SEEDS)
    expected=(15 if task.startswith("weather") else 6)*len(SEEDS)
    if len(output)!=expected:
        raise ValueError("Missing fit")
    return pd.DataFrame(output)


def main(save):
    torch.set_num_threads(1)
    detail=pd.concat([audit(t) for t in TASKS],ignore_index=True)
    cols=[k for k in detail if k.endswith(("_weights","_moments"))]
    summary=detail.groupby("task",as_index=False).agg({"seed":"size","warm":"sum","fit_seconds":"sum",
        "calibration_seconds":"sum",**{k:"max" for k in cols}}).rename(columns={"seed":"fits","warm":"warm_fits"})
    files={}
    for path,frame in [(ROOT/"training_by_fit.csv",detail),(ROOT/"training_summary.csv",summary)]:
        if save:
            frame.to_csv(path,index=False)
        pd.testing.assert_frame_equal(frame,pd.read_csv(path,float_precision="round_trip"),check_exact=True)
        files[path.as_posix()]=sha(path)
    for task in TASKS:
        p=ROOT/task/"training_lock.json"
        files[p.as_posix()]=sha(p)
    record=dict(source=sha(Path(__file__)),files=files)
    receipt=ROOT/"training_check.json"
    if save:
        write(receipt,record)
    if read(receipt)!=record:
        raise ValueError("Changed audit receipt")
    print(summary.to_string(index=False))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save",action="store_true",help="Also produce CSV summaries and receipt")
    main(parser.parse_args().save)
