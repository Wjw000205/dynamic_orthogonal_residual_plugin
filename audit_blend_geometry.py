"""Retrospective nested risk relaxations on the exact blend weights and clocks.

No model selection. A finer group inherits the parent's prequential live trajectories
in the last relaxation, so its action set contains the previous one exactly.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from blend_data import ROOT,Data,TASKS,SEEDS
from fit_calibration import matrix
from gain_runtime import read_plans
from k_policy import periods,pooled,sums,partition
from native import sha,write
from oci_study import read
from online_policy import H,settled,strengths
from orthogonal_bands import cosine_basis
from select_k import observations
from soft_policy import optimum
from train_gain import verify

OUT=ROOT/"geometry_audit"
OUT.mkdir(parents=True,exist_ok=True)


def ratio(x,y):
    return np.divide(x,y,out=np.zeros_like(x,dtype=float),where=y>0)


def value(m,a,b):
    c,d,v,w,r=m
    return 2*(a*c+b*d)-a*a*v-2*a*b*w-b*b*r


def triangle(m):
    """Maximize gain for scale a+b*live on a>=0,b>=0,a+b<=1.

    Check all three edges and the feasible interior stationary point.
    Singular quadratics have an optimum on an edge.
    """
    c,d,v,w,r=m
    clip=lambda x:np.clip(x,0.,1.)
    z=clip(ratio(d-c+v-w,v-2*w+r))
    best=np.maximum.reduce([value(m,clip(ratio(c,v)),0.),value(m,0.,clip(ratio(d,r))),value(m,1-z,z)])
    det=v*r-w*w
    a,b=ratio(c*r-d*w,det),ratio(d*v-c*w,det)
    valid=(det>1e-13*v*r)&(a>=0)&(b>=0)&(a+b<=1)
    return np.maximum(best,np.where(valid,value(m,a,b),0.))


def static_optimum(c,v,groups):
    """Common static action per interval. Exact best boundaries for original K."""
    left=[g["cols"][0] for g in groups]
    right=[g["cols"][-1]+1 for g in groups]
    def score(l=None,r=None):
        x,y=(sums(z) if l is None else sums(z,l,r) for z in (c,v))
        return optimum(2*x-y,np.maximum(0.,y))[1].max(0)
    edges=partition(score(),count=len(groups))
    fixed=[0,1,2,3,8,16,32,H]
    return dict(static_current=score(left,right).sum(),static_same_K=score(edges[:-1],edges[1:]).sum(),
                static_fixed=score(fixed[:-1],fixed[1:]).sum(),
                static_single=optimum(2*c-v,v)[1].max(0).sum(),best_edges=" ".join(map(str,edges)))


def channel(ticks,p,y,groups,prior,mass):
    # p [N,7,96] contains every frozen candidate, y is the observed residual in DCT.
    left=[g["cols"][0] for g in groups]
    rank=np.array([len(g["cols"]) for g in groups])
    j=np.asarray([g["action"] for g in groups])
    mix=np.asarray([g["blend"] for g in groups])
    idx=np.arange(len(groups))
    np.testing.assert_allclose(prior[j,idx],[g["alpha"] for g in groups],atol=1e-9)
    c=p*y[:,None,:]
    v=p*p
    combine=lambda x:np.add.reduceat(x,left,axis=-1)
    live=strengths(prior,np.arange(7)[:,None],settled(ticks,combine(c)),settled(ticks,combine(v)),
                   mass[:,None,None],"family")
    u=np.repeat(live,rank,axis=-1)
    mean=lambda x:x.mean(0)/H
    m=np.stack([mean(c),mean(c*u),mean(v),mean(v*u),mean(v*u*u)])
    selected=m[:,np.repeat(j,rank),np.arange(H)]
    a=prior[j,idx]
    col=value(selected,np.repeat(a*(1-mix),rank),np.repeat(mix,rank))
    actual=combine(col)
    # Optimize blend on the original static/live segment, including zero-displacement cases.
    sub=combine(m)[:,j,idx]
    x,d,z,w,r=sub
    frac=np.clip(ratio(d-a*x-a*w+a*a*z,r-2*a*w+a*a*z),0.,1.)
    beta=np.maximum(actual,value(sub,a*(1-frac),frac))
    strength=triangle(sub)
    rematch=triangle(combine(m)).max(0)
    split=combine(triangle(m).max(0))
    ladder=np.stack([actual,beta,strength,rematch,split])
    if np.diff(ladder,axis=0).min() < -1e-9:
        raise ArithmeticError("Non-nested diagnostic")
    pos,neg=combine(col.clip(min=0)),combine((-col).clip(min=0))
    result=dict(actual=actual,beta=beta,strength=strength,rematch=rematch,split=split,
                harmful=(-actual).clip(min=0),harmful_cols=neg,
                mixed_cancel=np.minimum(pos,neg),split_scale=combine(triangle(selected))-strength,
                action=j,rank=rank,left=left)
    static=static_optimum(m[0],m[2],groups)
    if static["static_same_K"]+1e-9<static["static_current"] or static["static_current"]>rematch.sum()+1e-9:
        raise ArithmeticError("Inconsistent static optimum")
    return result,static,col


def run(task):
    data=Data(task)
    root=data.root
    for lock in ("training_lock","policy_lock","evaluation"):
        verify(root/(lock+".json"))
    rows,statics,columns=[],[],[]
    u=cosine_basis(H).numpy()
    worst=0.
    for f in data.folds:
        ticks=np.asarray(data.blocks[f]["evaluation"],dtype=np.int64)
        mass=settled(ticks,np.ones(len(ticks)))
        archived=pd.read_csv(root/f/"groups.csv.gz").query("arm=='blend'").set_index(["seed","channel","slot"])
        for seed in SEEDS:
            folder=root/f/str(seed)
            m=read_plans(folder)
            cur=matrix(folder/"calibration.npz")
            prev=[matrix(p) for p in read(folder/"selection.json")["inputs"]["prior"]]
            p,e=observations(data,folder,ticks)
            y=e@u
            for c,label in enumerate(data.channels):
                groups=m["plans"]["blend"][c]["groups"]
                left=[g["cols"][0] for g in groups]
                right=[g["cols"][-1]+1 for g in groups]
                d,v=pooled(*periods(cur,prev,c,final=True))
                a=optimum(sums(d,left,right),np.maximum(0.,sums(v,left,right)))[0]
                result,static,col=channel(ticks,np.ascontiguousarray(p[:,c]),y[:,c],groups,a,mass)
                ix=archived.loc[[(seed,label,i) for i in range(len(groups))]]
                for k,old in [("actual","gain"),("beta","oracle_gain")]:
                    diff=np.max(np.abs(result[k]-ix[old].to_numpy()))
                    if diff>1e-9:
                        raise ArithmeticError("Archived group parity failed")
                    worst=max(worst,float(diff))
                meta=dict(task=task,fold=f,seed=seed,channel=label,n=len(ticks))
                rows.append(pd.DataFrame(result).assign(**meta))
                statics.append(dict(**meta,K=len(groups),**static))
                columns.append(pd.DataFrame(dict(column=np.arange(H),gain=col)).assign(**meta))
            del p
        print(task,f,"verified",flush=True)
    files={}
    for name,frame in [("groups",pd.concat(rows)),("static",pd.DataFrame(statics)),("columns",pd.concat(columns))]:
        path=OUT/(task+"_"+name+".csv.gz")
        frame.to_csv(path,index=False,compression=dict(method="gzip",mtime=0))
        files[path.as_posix()]=sha(path)
    for name in ("training_lock","policy_lock","evaluation"):
        path=root/(name+".json")
        files[path.as_posix()]=sha(path)
    write(OUT/(task+"_audit.json"),dict(source=sha(__file__),max_parity_error=worst,files=files))


def summarize():
    totals=[]
    for task in TASKS:
        record=verify(OUT/(task+"_audit.json"))
        if record["source"]!=sha(__file__):
            raise ValueError("Changed analysis code")
        g,s=[pd.read_csv(OUT/(task+"_"+name+".csv.gz")) for name in ("groups","static")]
        for level,keys in [("task",[]),("fold",["fold"]),("seed",["seed"]),("channel",["channel"])]:
            for name,sub in s.groupby(keys[0]) if keys else [("all",s)]:
                part=g[g[keys[0]]==name].copy() if keys else g.copy()
                denom=sub.n.sum()
                avg=lambda x:float((part.n*x).sum()/denom)
                row=dict(task=task,level=level,unit=name)
                for k in ["actual","beta","strength","rematch","split","harmful","harmful_cols","mixed_cancel","split_scale"]:
                    row[k]=avg(part[k])
                row["rank1_harm"]=avg(part.harmful*(part["rank"]==1))
                row["rank1_share"]=row["rank1_harm"]/row["harmful"] if row["harmful"]>0 else np.nan
                for k in ["static_current","static_same_K","static_fixed","static_single"]:
                    row[k]=np.average(sub[k],weights=sub.n)
                totals.append(row)
    path=OUT/"risk_ladder.csv"
    pd.DataFrame(totals).to_csv(path,index=False)
    write(OUT/"risk_lock.json",dict(source=sha(__file__),files={path.as_posix():sha(path)}))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tasks",nargs="*")
    parser.add_argument("--summarize",action="store_true")
    args=parser.parse_args()
    torch.set_num_threads(1)
    with threadpool_limits(limits=1,user_api="blas"):
        for t in args.tasks:
            if t not in TASKS:
                parser.error("Unknown task")
            run(t)
        if args.summarize:
            summarize()
