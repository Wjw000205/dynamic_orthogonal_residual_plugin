"""Exploratory matched seven-group test. Choose contiguous boundaries from prior periods only."""
import argparse
import gzip
import json

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

import cross_heads
import gain_heads
from cal_policy import apply,describe
from cal_runtime import Maps
from cross_geometry import ALL,REFERENCE,directory,folds
from cross_study import ROOT,Data,SEEDS,DEVICE
from fit_calibration import matrix
from gain_runtime import bundle_from,read_plans
from native import sha,write
from oci_study import read
from online_data import Timeline
from score_online import calibrate
from soft_policy import diagonal,history,pool,refine,optimum
from train_gain import verify

OUT=ROOT/"cuts"


def partition(d,v,k):
    """Best additive score over k nonempty intervals. Pairs of endpoints are half-open."""
    n=d.shape[-1]
    if d.shape!=v.shape or not 1<=k<=n:
        raise ValueError("Invalid partition problem")
    i,j=np.triu_indices(n+1,1)
    def sums(x):
        p=np.pad(x.cumsum(-1),((0,0),(1,0)))
        return p[:,j]-p[:,i]
    score=np.full((n+1,n+1),-np.inf)
    score[i,j]=optimum(sums(d),sums(v))[1].max(axis=0)
    best=np.full(n+1,-np.inf)
    best[0]=0.
    back=[]
    for _ in range(k):
        candidate=best[:,None]+score
        back.append(candidate.argmax(0))
        best=candidate.max(0)
    cuts=[n]
    for indices in reversed(back):
        cuts.append(int(indices[cuts[-1]]))
    return cuts[::-1],float(best[n])


def choose(folder,m,reference,recipe):
    record=read(folder/("selection.json" if reference else "fit.json"))
    priors=record["inputs" if reference else "identity"]["prior"]
    if any(sha(p)!=h for p,h in priors.items()):
        raise ValueError("Changed prior")
    prev=[matrix(p) for p in priors]
    cur=matrix(folder/"calibration.npz")
    prior,mass=history(prev)
    plans,rows=[],[]
    for c,channel in enumerate(m["channels"]):
        match,scale=[pool(cur,c,count,prior,mass) for count in (3,4)]
        d,v=diagonal(np.eye(8),match)[:,:5]
        groups=[]
        fix=m["plans"]["cal_fixed"][c]
        fixed=refine(fix,match,scale,limit=5)
        for band,left,right,k in [("low",0,8,4),("high",8,96,3)]:
            edges,value=partition(d[:,left:right],v[:,left:right],k)
            edges=[x+left for x in edges]
            ref=sum(g["selection_gain"] for g in fixed["groups"] if left<=g["cols"][0]<right)
            if value<ref-1e-10:
                raise ArithmeticError("DP worse than feasible fixed cuts")
            rows.append(dict(channel=channel,position=c,band=band,edges=" ".join(map(str,edges)),
                             calibration_gain=value,fixed_calibration_gain=ref))
            for a,b in zip(edges,edges[1:]):
                groups.append(dict(cols=list(range(a,b)),action=0,band="low" if band=="low" else f"{a}-{b-1}"))
        selected=refine(dict(q=np.eye(8).tolist(),groups=groups),match,scale,limit=5)
        plans.append(apply(selected,describe(selected,c,cur,prev),recipe))
    return plans,rows


@torch.inference_mode()
def score(data,ticks,folder,m,plan,reference):
    maps=Maps({"cuts":plan},DEVICE)
    net=(gain_heads if reference else cross_heads).load(bundle_from(folder,m),DEVICE)
    ids=np.searchsorted(data.ticks,ticks) if reference else ticks
    raw,target,errors,high=[],[],[],[]
    for i in range(0,len(ids),64):
        x,b,y=data.batch(ids[i:i+64])
        e=(y.double()-b).mT
        a=e@maps.dct
        p=maps.raw_coefficients(net(x,b))[:,0]
        q=p[...,8:]*maps.alpha[0,:,8:]
        raw.append(p[...,:8].cpu().numpy())
        target.append(a[...,:8].cpu().numpy())
        errors.append((e-q@maps.dct[:,8:].T).cpu())
        high.append(((2*a[...,8:]-q)*q).sum((1,2)).cpu().numpy()/(96*data.c))
    raw,target=np.concatenate(raw),np.concatenate(target)
    cols=[v[0,:,:8].cpu().numpy() for v in (maps.owner,maps.alpha,maps.selected_action)]
    w=calibrate(ticks,raw,target,*cols,["family"])[0]["family"]
    p=raw*w
    low=((2*target-p)*p).sum((1,2))/(96*data.c)
    err=torch.cat(errors)-torch.from_numpy(p)@maps.dct[:,:8].T.cpu()
    return pd.DataFrame(dict(origin=ticks,mse=err.square().mean((1,2)).numpy(),
                             mae=err.abs().mean((1,2)).numpy(),low=low,high=np.concatenate(high)))


def run(task):
    root=directory(task)
    verify(root/"policy_lock.json")
    reference=task==REFERENCE
    data=Timeline() if reference else Data(task)
    data.c=len(data.channels)
    recipe=read("reports_cal/attenuation.json")["models"]["soft_ridge"]["cal"]
    dest=OUT/task
    dest.mkdir(exist_ok=True)
    files={str(p):sha(p) for p in [OUT/"protocol.json",root/"policy_lock.json","cross_cuts.py","reports_cal/attenuation.json"]}
    boundaries=[]
    jobs=[]
    for f in folds(task):
        ticks=np.asarray(read(root/f/"windows.json")["evaluation"])
        for seed in SEEDS:
            folder=root/f/str(seed)
            m=read_plans(folder)
            plans,rows=choose(folder,m,reference,recipe)
            boundaries.extend(dict(**r,fold=f,seed=seed) for r in rows)
            path=dest/f"{f}_{seed}.json.gz"
            path.write_bytes(gzip.compress(json.dumps(plans,allow_nan=False).encode(),mtime=0))
            files[path.as_posix()]=sha(path)
            jobs.append((f,seed,ticks,folder,m,plans))
    path=dest/"boundaries.csv"
    pd.DataFrame(boundaries).to_csv(path,index=False)
    files[path.as_posix()]=sha(path)
    write(dest/"selection.json",dict(files=files.copy()))
    frames=[]
    for f,seed,ticks,folder,m,plans in jobs:
        frames.append(score(data,ticks,folder,m,plans,reference).assign(fold=f,seed=seed))
    path=dest/"origins.csv.gz"
    pd.concat(frames,ignore_index=True).to_csv(path,index=False,compression=dict(method="gzip",mtime=0))
    files[path.as_posix()]=sha(path)
    files[(dest/"selection.json").as_posix()]=sha(dest/"selection.json")
    write(dest/"evaluation.json",dict(files=files))
    print(task,"contiguous cuts scored",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tasks",nargs="+",choices=ALL)
    torch.set_num_threads(1)
    with threadpool_limits(limits=1,user_api="blas"):
        for task in parser.parse_args().tasks:
            run(task)
