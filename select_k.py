"""Fit segmentation and online gates before opening each task's evaluation panel."""
import argparse
import copy
import gzip
import json
import time

import numpy as np
import torch
from threadpoolctl import threadpool_limits

import cross_heads
from fit_calibration import matrix
from gain_runtime import bundle_from
from k_data import ROOT,Data,SEEDS,TASKS,DEVICE
from k_policy import decisions,layout,structures
from k_runtime import compile_groups,VERSION
from native import sha,write
from oci_study import read
from online_policy import CONFIG,H
from orthogonal_bands import cosine_basis
from train_gain import verify
from weather_roll_data import locked

PLAN=read(ROOT/"protocol.json")


@torch.inference_mode()
def observations(data,folder,ticks):
    fit=read(folder/"fit.json")
    model=cross_heads.load(bundle_from(folder,fit),DEVICE)
    p=np.empty((len(ticks),data.c,len(cross_heads.NAMES),H))
    error=np.empty((len(ticks),data.c,H))
    for i in range(0,len(ticks),64):
        sl=slice(i,i+64)
        x,b,y=data.batch(ticks[sl])
        p[sl]=model(x,b).cpu().numpy()
        error[sl]=(y.double()-b).mT.cpu().numpy()
    return p,error


def gather(pred,targets):
    groups,owner=layout(targets)
    actions=np.asarray([g["action"] for g in groups])[owner]
    return np.take_along_axis(pred,actions[None,:,None,:],axis=2)[:,:,0]


def select(data,fold,seed,previous):
    w=data.blocks[fold]
    folder=data.root/fold/str(seed)
    current=matrix(folder/"calibration.npz")
    prior=[matrix(p) for p in previous]
    plans={}
    for c in range(data.c):
        for name,target in structures(current,prior,c).items():
            plans.setdefault(name,[]).append(target)
    ticks=np.asarray(w["p2"]+w["p3"],dtype=np.int64)
    if (len(ticks) and (ticks[-1]+H>w["start"] or max(w["p0"]+w["p1"],default=-10**12)+H>ticks[0])):
        raise ValueError("Overlapping structure, gate or evaluation labels")
    pred,error=observations(data,folder,ticks)
    target=error@cosine_basis(H).numpy()
    for targets in plans.values():
        decisions(targets,ticks,gather(pred,targets),target)
    for name in ("static","always"):
        plans[name]=copy.deepcopy(plans["adaptive"])
        for t in plans[name]:
            for g in t["groups"]:
                g["online"]=name=="always" and g["action"]!=0
    if set(plans)!=set(PLAN["arms"]):
        raise ValueError("Unexpected experiment arms")
    for t in plans.values():
        compile_groups(t)
    fit=read(folder/"fit.json")
    return dict(version=VERSION,task=data.task,fold=fold,seed=seed,base=data.binding,
        channels=data.channels,history=336,start=w["start"],end=w["end"],actions=list(cross_heads.NAMES),
        heads_sha=fit["heads_sha"],ridge_sha=fit["ridge_sha"],online_config=CONFIG,
        plans={k:plans[k] for k in PLAN["arms"]})


def run(task):
    data=Data(task)
    training=data.root/"training_lock.json"
    verify(training)
    files={str(p):sha(p) for p in [training,ROOT/"protocol.json","select_k.py","k_policy.py","k_runtime.py",
                                     "online_policy.py","soft_policy.py","cross_heads.py","k_data.py"]}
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
                    path.write_bytes(gzip.compress(json.dumps(plan,allow_nan=False).encode(),mtime=0))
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
