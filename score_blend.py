"""Delayed online scoring and hindsight-only attribution for locked policies."""
import argparse

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from blend_data import Data,TASKS,SEEDS
from blend_policy import replay
from cross_heads import NAMES
from gain_runtime import read_plans
from k_policy import layout
from native import write,sha
from online_policy import H,settled
from orthogonal_bands import cosine_basis
from select_k import observations,gather
from train_gain import verify

BANDS=[(0,8),(8,16),(16,32),(32,96)]
SHARED={"adaptive":"blend_only","match_only":"blend","always":"blend","static":"blend","constant":"blend"}


def losses(error):
    return pd.DataFrame(dict(mse=np.square(error).mean((1,2)),mae=np.abs(error).mean((1,2))))


def score(data,fold,seed,ticks):
    folder=data.root/fold/str(seed)
    m=read_plans(folder)
    if (m["task"],m["fold"],m["seed"],m["channels"],m["base"])!=(data.task,fold,seed,data.channels,data.binding):
        raise ValueError("Wrong policy binding")
    u=cosine_basis(H).numpy()
    pred,error=observations(data,folder,ticks)
    target=error@u
    base=losses(error)
    panels=[base.assign(arm="base")]
    take=np.unique(np.r_[0,np.minimum(len(ticks)-1,[95,96,97,191]),np.arange(0,len(ticks),144),len(ticks)-1])
    mass=settled(ticks,np.ones(len(ticks)))
    trace=dict(ticks=ticks[take],mass=mass[take])
    rows,bands=[],[]
    worst=0.
    for source,plans in m["plans"].items():
        if source in SHARED:
            continue
        groups,owner=layout(plans)
        prior=np.array([g["alpha"] for g in groups])
        raw=gather(pred,plans)
        _,live,c,v=replay(plans,ticks,raw,target)
        displacement=live-prior
        # Group means make the effect of any constant mixture exactly quadratic.
        static=(prior*(2*c-prior*v)).mean(0)/H
        linear=(displacement*(c-prior*v)).mean(0)/H
        energy=(displacement**2*v).mean(0)/H
        oracle=np.clip(np.divide(linear,energy,out=np.zeros_like(linear),where=energy>0),0.,1.)
        value=lambda a:static+2*a*linear-a*a*energy
        for arm in [source]+[k for k,s in SHARED.items() if s==source]:
            items,labels=layout(m["plans"][arm])
            np.testing.assert_array_equal(labels,owner)
            if any((g["action"],g["alpha"])!=(h["action"],h["alpha"]) for g,h in zip(groups,items)):
                raise ValueError("Paired action mismatch")
            blend=np.array([g["blend"] for g in items])
            weights=prior+blend*displacement
            if not np.isfinite(weights).all() or weights.min()<-1e-13 or weights.max()>1+1e-13:
                raise ArithmeticError("Invalid mixture")
            np.testing.assert_allclose(weights[mass==0],np.broadcast_to(prior,weights[mass==0].shape),atol=1e-12)
            if arm in ("blend","fixed_blend"):
                trace[arm]=weights[take][:,owner]
            # Bound working memory even for full Weather months.
            frames=[]
            sums=np.zeros(H)
            for start in range(0,len(ticks),128):
                sl=slice(start,start+128)
                coeff=raw[sl]*weights[sl][:,owner]
                panel=losses(error[sl]-coeff@u.T)
                frames.append(panel)
                gain=(2*target[sl]-coeff)*coeff/H
                sums+=gain.sum((0,1))
                gap=np.abs(base.mse.to_numpy()[sl]-panel.mse.to_numpy()-gain.sum((1,2))/data.c).max()
                if not np.isfinite(gap) or gap>1e-9:
                    raise ArithmeticError("Orthogonal risk identity failed")
                worst=max(worst,float(gap))
            panel=pd.concat(frames,ignore_index=True)
            panels.append(panel.assign(arm=arm))
            for left,right in BANDS:
                bands.append(dict(arm=arm,band=f"{left}-{right-1}",n=len(ticks),
                                  gain=sums[left:right].sum()/(data.c*len(ticks))))
            actual=value(blend)
            np.testing.assert_allclose(actual.sum()/data.c,base.mse.mean()-panel.mse.mean(),atol=1e-10)
            online=value(1.)
            best=value(oracle)
            i=0
            for channel,t in zip(data.channels,m["plans"][arm]):
                for slot,g in enumerate(t["groups"]):
                    rows.append(dict(arm=arm,channel=channel,slot=slot,K=len(t["groups"]),n=len(ticks),
                        start=g["cols"][0],end=g["cols"][-1]+1,rank=len(g["cols"]),expert=NAMES[g["action"]],
                        prior=g["alpha"],blend=g["blend"],hard=g["hard"],support=g["support"],
                        raw_optimum=g["raw_optimum"],mean_alpha=weights[:,i].mean(),
                        gain=actual[i],static_gain=static[i],online_gain=online[i],oracle_gain=best[i],
                        oracle_blend=oracle[i],displacement_energy=energy[i]))
                    i+=1
    panel=pd.concat(panels,ignore_index=True)
    panel["origin"]=np.tile(ticks,len(panels))
    path=folder/"trace.npz"
    np.savez_compressed(path,**trace)
    frames=dict(origins=panel,groups=pd.DataFrame(rows),bands=pd.DataFrame(bands))
    return {k:v.assign(fold=fold,seed=seed) for k,v in frames.items()},worst,path


def run(task):
    data=Data(task)
    lock=data.root/"policy_lock.json"
    verify(lock)
    verify(data.root/"training_lock.json")
    files={}
    worst=0.
    for fold in data.folds:
        ticks=np.asarray(data.blocks[fold]["evaluation"],dtype=np.int64)
        outputs=[]
        for seed in SEEDS:
            tables,gap,path=score(data,fold,seed,ticks)
            worst=max(worst,gap)
            outputs.append(tables)
            files[path.as_posix()]=sha(path)
        for k in outputs[0]:
            path=data.root/fold/(k+".csv.gz")
            pd.concat([z[k] for z in outputs],ignore_index=True).to_csv(path,index=False,
                compression=dict(method="gzip",compresslevel=3,mtime=0))
            files[path.as_posix()]=sha(path)
        print(task,fold,"scored",flush=True)
    write(data.root/"evaluation.json",dict(policy_lock=sha(lock),source=sha(__file__),
                                          max_gain_identity_error=worst,files=files))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tasks",nargs="+",choices=TASKS)
    torch.set_num_threads(1)
    with threadpool_limits(limits=1,user_api="blas"):
        for task in parser.parse_args().tasks:
            run(task)
