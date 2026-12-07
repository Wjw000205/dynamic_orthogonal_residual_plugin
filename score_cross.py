"""Delayed prequential replay of locked policies. Hindsight diagnostics never select forecasts."""
import argparse
import time

import numpy as np
import pandas as pd
import torch

import cross_heads as gain_heads
from cal_runtime import Maps
from gain_runtime import bundle_from, read_plans
from native import sha, write
from oci_study import DEVICE
from cross_study import Data, PLAN, TASKS, SEEDS
from online_runtime import ONLINE
from score_online import calibrate, diagnostic
from online_policy import CONFIG, H, settled
from soft_policy import FIELDS, statistics
from train_gain import verify

BATCH = 64


@torch.inference_mode()
def score(t,month,seed,ids):
    folder=t.root/month/str(seed)
    m=read_plans(folder)
    if (m["version"],m["online_config"],m["fold"],m["seed"],m["channels"],m["base"])!=(
            PLAN["version"],CONFIG,month,seed,t.channels,t.binding):
        raise ValueError("Changed model binding")
    experts=gain_heads.load(bundle_from(folder,m),DEVICE)
    maps=Maps(m["plans"],DEVICE)
    online=ONLINE
    names=maps.names+list(online)
    index=[maps.names.index(online.get(a,[a])[0]) for a in names]
    sources=sorted(set(a for a,_ in online.values()))
    ticks=np.asarray(ids)
    n=len(ids)
    # Cache selected raw low predictions and projected observations separately.
    # Predictions are functions only of X and B. Outcomes enter decisions exclusively via settled().
    stats={k:0. for k in FIELDS}
    base,relaxed_lo,relaxed_hi=np.zeros((3,t.c))
    raw,target=[],[]
    for start in range(0,n,BATCH):
        x,b,y=t.batch(ids[start:start+BATCH])
        p=experts(x,b)
        e=(y.double()-b).mT
        a=e@maps.dct
        raw.append(maps.raw_coefficients(p)[...,:8].cpu().numpy())
        target.append(maps.rotate_target(a)[...,:8].cpu().numpy())
        for k,v in zip(FIELDS,statistics(a,p)):
            stats[k]+=v.cpu().numpy()*len(x)/n
        base+=e.square().sum((0,2)).cpu().numpy()/(H*n)
        # Valid relaxation allowing unrestricted low reconstruction and pointwise high choice.
        z=p[...,8:]
        h=a[:,:,None,8:]
        q=torch.where(z!=0,(h/z).clamp(0.,1.),0.)*z
        relaxed_hi+=((2*h-q)*q).amax(2).sum((0,2)).cpu().numpy()/(H*n)
        relaxed_lo+=a[...,:8].square().sum((0,2)).cpu().numpy()/(H*n)
    raw,target=map(np.concatenate,(raw,target))
    weights,details={},{}
    for src in sources:
        i=maps.names.index(src)
        prior=maps.alpha[i,:,:8].cpu().numpy()
        owner=maps.owner[i,:,:8].cpu().numpy()
        action=maps.selected_action[i,:,:8].cpu().numpy()
        if any((min(g["cols"])<8)!=(max(g["cols"])<8) for t0 in m["plans"][src] for g in t0["groups"]):
            raise ValueError("Mixed frequency group")
        modes=[v for s,v in online.values() if s==src]
        w,c,v=calibrate(ticks,raw[:,i],target[:,i],owner,prior,action,modes)
        weights[src]=np.broadcast_to(prior,c.shape)
        details[src]=(prior,c,v)
        for name,(s,mode) in online.items():
            if s==src:
                weights[name]=w[mode]
                np.testing.assert_allclose(weights[name][ticks<ticks[0]+H],weights[src][ticks<ticks[0]+H],atol=1e-12)
    # Apply all policies on the identical origins. The high columns stay bit-identical.
    frames=[]
    high=np.zeros((len(names),t.c))
    worst=0.
    for start in range(0,n,BATCH):
        sl=slice(start,start+BATCH)
        x,b,y=t.batch(ids[sl])
        e=(y.double()-b).mT
        pred=maps.coefficients(experts(x,b))[:,index]
        for name in online:
            j=names.index(name)
            pred[:,j,:,:8]=torch.as_tensor(raw[sl,index[j]]*weights[name][sl],device=DEVICE)
        coeff=maps.rotate_target(e@maps.dct)[:,index]
        gain=(2*coeff-pred)*pred
        high+=gain[...,8:].sum((0,3)).cpu().numpy()/(H*n)
        # Online arms share their source rotation. Expand it in the same order as pred.
        lo=(pred[...,:8].unsqueeze(-2)@maps.q[index].mT).squeeze(-2)
        delta=torch.cat((lo,pred[...,8:]),dim=-1)@maps.dct.T
        err=torch.cat((e[:,None],e[:,None]-delta),dim=1)
        mse=err.square().mean((2,3))
        gap=float((mse[:,:1]-mse[:,1:]-gain.mean((2,3))).abs().max())
        if not torch.isfinite(mse).all() or gap>1e-8:
            raise ArithmeticError("Invalid forecast or orthogonal risk mismatch")
        worst=max(worst,gap)
        values=torch.stack((mse,err.abs().mean((2,3))),-1)
        frame=pd.DataFrame(values.cpu().numpy().reshape(-1,2),columns=["mse","mae"])
        frame["fold"],frame["seed"]=month,seed
        frame["origin"]=np.repeat(ticks[sl],len(names)+1)
        frame["arm"]=np.tile(["base",*names],len(x))
        frames.append(frame)
    panel=pd.concat(frames,ignore_index=True)
    groups=[]
    for name,alpha in weights.items():
        src=online.get(name,[name])[0]
        h=high[names.index(name)]
        np.testing.assert_allclose(h,high[names.index(src)],atol=1e-13,rtol=0)
        groups.append(diagnostic(month,seed,name,t.channels,m["plans"][src],alpha,*details[src],h))
    groups=pd.concat(groups,ignore_index=True)
    totals=groups.groupby("arm")[["gain","high_gain"]].sum().sum(axis=1)/t.c
    scores=panel.groupby("arm").mse.mean()
    np.testing.assert_allclose(totals,scores.base-scores.loc[totals.index],atol=1e-10,rtol=0)
    if scores.base-scores.min()>(relaxed_lo+relaxed_hi).mean()+1e-10:
        raise ArithmeticError("Online upper bound violated")
    # Sparse trace for independent streaming parity and diagnosis, including first maturity.
    take=np.unique(np.r_[0,np.minimum(n-1,[95,96,97,191]),np.arange(0,n,144),n-1])
    trace=folder/"trace.npz"
    np.savez_compressed(trace,ticks=ticks[take],mass=settled(ticks,np.ones(n))[take],
                        **{name:alpha[take] for name,alpha in weights.items()})
    path=t.root/month/f"evaluation_{seed}.npz"
    np.savez_compressed(path,**stats,base=base,channels=np.asarray(t.channels),n=n,
                        relaxed=relaxed_lo+relaxed_hi,relaxed_low=relaxed_lo)
    return panel,groups,worst,[path,trace]


def run(task):
    t=Data(task)
    root=t.root
    lock=root/"policy_lock.json"
    verify(lock)
    files={}
    worst=0.
    for fold in t.folds:
        start=time.perf_counter()
        panels,groups=[],[]
        for seed in SEEDS:
            frame,parts,err,paths=score(t,fold,seed,t.blocks[fold]["evaluation"])
            panels.append(frame)
            groups.append(parts)
            worst=max(worst,err)
            for path in paths:
                files[path.as_posix()]=sha(path)
        for name,frames in [("origins",panels),("groups",groups)]:
            path=root/fold/(name+".csv.gz")
            pd.concat(frames,ignore_index=True).to_csv(path,index=False,compression=dict(method="gzip",mtime=0,compresslevel=3))
            files[path.as_posix()]=sha(path)
        print(task,fold,"scored",round(time.perf_counter()-start,2),flush=True)
    code={p:sha(p) for p in ("score_cross.py","score_online.py","online_runtime.py","gain_runtime.py","soft_runtime.py")}
    write(root/"evaluation.json",dict(policy_lock=sha(lock),code=code,max_gain_identity_error=worst,files=files))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tasks",nargs="+",choices=TASKS)
    for task in parser.parse_args().tasks:
        run(task)
