"""Build paired plans from the new expert fits and exclusively pre-evaluation evidence."""
import argparse
import gzip
import json
import time

import numpy as np
import torch
from threadpoolctl import threadpool_limits

import cross_heads
from blend_data import ROOT,Data,SEEDS,TASKS
from blend_policy import calibrate,rematch,split_high,variant
from blend_runtime import compile_groups,VERSION
from fit_calibration import matrix
from k_policy import structures
from native import sha,write
from oci_study import read
from online_policy import CONFIG,H
from orthogonal_bands import cosine_basis
from select_k import observations,gather
from train_gain import verify
from weather_roll_data import locked

PLAN=read(ROOT/"protocol.json")


def select(data,fold,seed,previous):
    w=data.blocks[fold]
    folder=data.root/fold/str(seed)
    current=matrix(folder/"calibration.npz")
    prior=[matrix(p) for p in previous]
    plans={k:[] for k in ("blend_only","fixed_old","blend","fixed_blend","ridge_blend","band_blend","unscreened")}
    for c in range(data.c):
        old=structures(current,prior,c)
        t=old["adaptive"]
        plans["blend_only"].append(t)
        plans["fixed_old"].append(old["fixed"])
        new=rematch(t,current,prior,c)
        plans["blend"].append(new["new"])
        plans["ridge_blend"].append(new["ridge"])
        plans["unscreened"].append(new["unscreened"])
        plans["fixed_blend"].append(rematch(old["fixed"],current,prior,c)["new"])
        plans["band_blend"].append(rematch(split_high(t),current,prior,c)["new"])
    ticks=np.asarray(w["p2"]+w["p3"],dtype=np.int64)
    if len(ticks) and (ticks[-1]+H>w["start"] or max(w["p0"]+w["p1"],default=-10**12)+H>ticks[0]):
        raise ValueError("Invalid label chronology")
    pred,error=observations(data,folder,ticks)
    target=error@cosine_basis(H).numpy()
    for targets in plans.values():
        calibrate(targets,ticks,gather(pred,targets),target)
    plans["adaptive"]=variant(plans["blend_only"],"hard")
    plans["fixed"]=variant(plans.pop("fixed_old"),"hard")
    plans["match_only"]=variant(plans["blend"],"hard")
    for name in ("static","always","constant"):
        plans[name]=variant(plans["blend"],name)
    if set(plans)!=(set(PLAN["arms"])-{"base"}):
        raise ValueError("Unexpected arms")
    for t in plans.values():
        compile_groups(t)
    fit=read(folder/"fit.json")
    return dict(version=VERSION,task=data.task,fold=fold,seed=seed,base=data.binding,
        channels=data.channels,history=336,start=w["start"],end=w["end"],actions=list(cross_heads.NAMES),
        heads_sha=fit["heads_sha"],ridge_sha=fit["ridge_sha"],online_config=CONFIG,
        plans={k:plans[k] for k in PLAN["arms"] if k!="base"})


def run(task):
    data=Data(task)
    training=data.root/"training_lock.json"
    verify(training)
    files={str(p):sha(p) for p in [training,ROOT/"protocol.json","select_blend.py","blend_policy.py",
        "blend_runtime.py","select_k.py","k_policy.py","online_policy.py","soft_policy.py","cross_heads.py","blend_data.py"]}
    ident=files.copy()
    history=[]
    for f in data.blocks:
        if f in data.folds:
            for seed in SEEDS:
                folder=data.root/f/str(seed)
                past=[data.root/h/str(seed)/"calibration.npz" for h in reversed(history[-3:])]
                path,receipt=folder/"plans.json.gz",folder/"selection.json"
                inputs=dict(source=ident,prior={p.as_posix():sha(p) for p in past})
                if not receipt.exists():
                    start=time.perf_counter()
                    plan=select(data,f,seed,past)
                    path.write_bytes(gzip.compress(json.dumps(plan,allow_nan=False,separators=(",",":")).encode(),mtime=0))
                    write(receipt,dict(inputs=inputs,plans=sha(path),seconds=time.perf_counter()-start))
                r=read(receipt)
                if r["inputs"]!=inputs or r["plans"]!=sha(path):
                    raise ValueError("Changed policy "+str(path))
                for p in (path,receipt):
                    files[p.as_posix()]=sha(p)
            print(task,f,"selected",flush=True)
        history.append(f)
    locked(data.root/"policy_lock.json",dict(files=files,folds=data.folds))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tasks",nargs="+",choices=TASKS)
    torch.set_num_threads(1)
    with threadpool_limits(limits=1,user_api="blas"):
        for task in parser.parse_args().tasks:
            run(task)
