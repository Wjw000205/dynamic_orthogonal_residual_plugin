"""Post-hoc orientation audit. Same fresh experts and blend rule; high groups held fixed."""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from blend_data import Data,ROOT,SEEDS,TASKS
from blend_policy import calibrate,rematch,replay
from fit_calibration import matrix
from gain_runtime import read_plans
from k_policy import layout
from native import sha,write
from oci_study import read
from orthogonal_bands import cosine_basis
from select_k import observations,gather
from summarize_adaptive import paired_intervals,seed_effects

OUT=ROOT/"geometry_audit"/"rotation"


def rotate_record(r,q):
    return dict(r,**{k:q[None,:,None].swapaxes(-1,-2)@r[k]@q[None,:,None] for k in ("low","power_low")})


def rotate(x,q):
    z=x.copy()
    z[...,:8]=np.einsum("nci,cij->ncj",x[...,:8],q) if x.ndim==3 else x[...,:8]@q
    return z


def low_plan(records,channels):
    edges=[*range(9),16,32,96]
    t=dict(groups=[dict(cols=list(range(a,b)),action=0) for a,b in zip(edges,edges[1:])])
    return [rematch(t,records[0],records[1:],c)["new"] for c in range(channels)]


def fit(data,f,seed,files):
    folder=data.root/f/str(seed)
    w=data.blocks[f]
    paths=[folder/"controls.json.gz",folder/"plans.json.gz",folder/"calibration.npz",folder/"selection.json",
           folder/"fit.json",folder/"heads.pt",folder.parent/"ridge.pt",folder.parent/"windows.json"]
    for path in paths:
        files[path.as_posix()]=sha(path)
    old=json.loads(gzip.decompress(paths[0].read_bytes()))
    if old["channels"]!=data.channels or old["seed"]!=seed or old["fold"]!=f:
        raise ValueError("Control binding mismatch")
    priors=read(paths[3])["inputs"]["prior"]
    if priors!=old["prior"]:
        raise ValueError("Different calibration history")
    for p,h in priors.items():
        if sha(p)!=h:
            raise ValueError("Changed historical evidence")
        files[p]=h
    records=[matrix(paths[2]),*[matrix(p) for p in priors]]
    q=np.asarray([t["q"] for t in old["plans"]["online"]])
    np.testing.assert_allclose(q.swapaxes(-1,-2)@q,np.broadcast_to(np.eye(8),q.shape),atol=1e-9,rtol=0)
    ticks=np.asarray(w["p2"]+w["p3"],dtype=np.int64)
    if ticks[-1]+96>w["start"]:
        raise ValueError("Overlapping labels")
    p,e=observations(data,folder,ticks)
    target=e@cosine_basis(96).numpy()
    plans={"fixed_blend":read_plans(folder)["plans"]["fixed_blend"]}
    for name,rotation in [("dct8",None),("rot8",q)]:
        if rotation is None:
            r,x,y=records,p,target
        else:
            r=[rotate_record(t,q) for t in records]
            x,y=rotate(p,q),rotate(target,q)
        t=low_plan(r,data.c)
        plans[name]=calibrate(t,ticks,gather(x,t),y)
        for new,base in zip(t,plans["fixed_blend"]):
            for g,h in zip(new["groups"][8:],base["groups"][4:],strict=True):
                if g["cols"]!=h["cols"] or g["action"]!=h["action"]:
                    raise ValueError("High action changed")
                np.testing.assert_allclose([g["alpha"],g["blend"]],[h["alpha"],h["blend"]],atol=1e-10,rtol=0)
    return q,plans


def evaluate(data,f,seed,q,plans):
    folder=data.root/f/str(seed)
    ticks=np.asarray(data.blocks[f]["evaluation"],dtype=np.int64)
    p,e=observations(data,folder,ticks)
    u=cosine_basis(96).numpy()
    target=e@u
    frames,channels=[],[]
    fixed_high=None
    for arm,t in plans.items():
        if arm=="rot8":
            p[...,:8]=p[...,:8]@q
            target[...,:8]=np.einsum("nci,cij->ncj",target[...,:8],q)
        raw=gather(p,t)
        groups,owner=layout(t)
        alpha,_,_,_=replay(t,ticks,raw,target)
        coeff=alpha[:,owner]*raw
        if fixed_high is None:
            fixed_high=coeff[...,8:].copy()
        else:
            np.testing.assert_allclose(coeff[...,8:],fixed_high,atol=1e-10,rtol=0)
        gain=(2*target-coeff)*coeff/96
        low=gain[...,:8].sum(-1)
        high=gain[...,8:].sum(-1)
        if arm=="rot8":
            coeff[...,:8]=np.einsum("nci,cji->ncj",coeff[...,:8],q)
        err=e-coeff@u.T
        mse=np.square(err).mean((1,2))
        np.testing.assert_allclose(mse+(low+high).mean(1),np.square(e).mean((1,2)),atol=1e-9,rtol=0)
        frames.append(pd.DataFrame(dict(task=data.task,fold=f,seed=seed,origin=ticks,arm=arm,
            mse=mse,mae=np.abs(err).mean((1,2)),low=low.mean(1),high=high.mean(1))))
        for c,ch in enumerate(data.channels):
            channels.append(dict(task=data.task,fold=f,seed=seed,channel=ch,arm=arm,n=len(ticks),
                                 low=low[:,c].mean(),high=high[:,c].mean()))
    return pd.concat(frames,ignore_index=True),pd.DataFrame(channels)


def run(task):
    data=Data(task)
    dest=OUT/task
    dest.mkdir(parents=True,exist_ok=True)
    files={k:sha(k) for k in ["audit_blend_rotation.py","blend_policy.py","k_policy.py","select_k.py","online_policy.py","soft_policy.py"]}
    jobs=[]
    for f in data.folds:
        for seed in SEEDS:
            q,plans=fit(data,f,seed,files)
            path=dest/f"{f}_{seed}.json.gz"
            path.write_bytes(gzip.compress(json.dumps(dict(q=q.tolist(),plans=plans),allow_nan=False).encode(),mtime=0))
            files[path.as_posix()]=sha(path)
            jobs.append((f,seed,q,plans))
    write(dest/"selection.json",dict(files=files.copy()))
    panels,parts=[],[]
    for f,seed,q,plans in jobs:
        a,b=evaluate(data,f,seed,q,plans)
        panels.append(a)
        parts.append(b)
        print(task,f,seed,flush=True)
    panel=pd.concat(panels,ignore_index=True)
    archived=[]
    for f in data.folds:
        path=data.root/f/"origins.csv.gz"
        files[path.as_posix()]=sha(path)
        archived.append(pd.read_csv(path).query("arm=='fixed_blend'"))
    key=["fold","seed","origin"]
    a=panel.query("arm=='fixed_blend'").set_index(key).sort_index()[["mse","mae"]]
    b=pd.concat(archived).set_index(key).sort_index()[["mse","mae"]]
    pd.testing.assert_frame_equal(a,b,check_exact=False,atol=1e-10,rtol=1e-10)
    for name,frame in [("origins",panel),("channels",pd.concat(parts))]:
        path=dest/(name+".csv.gz")
        frame.to_csv(path,index=False,compression=dict(method="gzip",mtime=0))
        files[path.as_posix()]=sha(path)
    write(dest/"evaluation.json",dict(max_reference_error=float((a-b).abs().max().max()),files=files))


def summarize(tasks):
    tables={}
    def add(k,t):
        tables.setdefault(k,[]).append(t.assign(task=task))
    for task in tasks:
        df=pd.read_csv(OUT/task/"origins.csv.gz")
        means={}
        for name,by in [("summary",[]),("by_seed",["seed"]),("by_fold",["fold"]),("by_fold_seed",["fold","seed"])]:
            g=df.groupby(by+["arm"])
            means[name]=g[["mse","mae","low","high"]].mean().join(g.origin.nunique().rename("n_origins")).reset_index()
            add(name,means[name])
        pairs=[(a,b,m) for a,b in [("rot8","dct8"),("rot8","fixed_blend"),("dct8","fixed_blend")] for m in ("mse","mae")]
        effects=seed_effects(means["by_fold_seed"],means["by_seed"],pairs)
        ci,_=paired_intervals(df,pairs,effects)
        add("paired",ci.drop(columns="primary"))
        rows=[]
        for a,b,m in pairs:
            e=effects[(effects.arm==a)&(effects.reference==b)&(effects.metric==m)]
            seeds=e[e.fold=="all"].reference_minus_arm
            f=e[e.fold!="all"].groupby("fold")[["reference_minus_arm","n_origins"]].mean()
            d,n=f.reference_minus_arm,f.n_origins
            loo=((d*n).sum()-d*n)/(n.sum()-n)
            rows.append(dict(arm=a,reference=b,metric=m,gain=seeds.mean(),seed_wins=int((seeds>0).sum()),
                fold_wins=int((d>0).sum()),folds=len(d),loo_min=loo.min(),
                stable=bool((seeds>0).all() and (d>0).mean()>.5 and loo.min()>0)))
        add("stability",pd.DataFrame(rows))
    for k,parts in tables.items():
        pd.concat(parts,ignore_index=True).to_csv(OUT/(k+".csv"),index=False)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tasks",nargs="+",choices=TASKS)
    parser.add_argument("--summarize",action="store_true")
    args=parser.parse_args()
    torch.set_num_threads(1)
    with threadpool_limits(limits=1,user_api="blas"):
        if args.summarize:
            summarize(args.tasks)
        else:
            for task in args.tasks:
                run(task)
