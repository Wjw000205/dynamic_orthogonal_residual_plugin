"""Post-hoc DCT partition sensitivity with the locked forward matcher and blend rule."""
import argparse
import gzip
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from blend_data import ROOT, TASKS, SEEDS, Data
from blend_policy import calibrate, rematch, replay
from fit_calibration import matrix
from gain_runtime import read_plans
from k_policy import layout
from native import sha, write
from oci_study import read
from orthogonal_bands import cosine_basis
from select_k import observations, gather
from summarize_adaptive import paired_intervals, seed_effects
from summarize_blend import aggregate, stability, validate, LEVELS
from train_gain import verify

OUT=ROOT/"geometry_audit"/"partitions"
NEW=["single","equal_k","pairs","columns"]
REF=["base","blend","fixed_blend"]
PAIRS=[(a,b,m) for a in NEW for b in REF for m in ("mse","mae")]
U=cosine_basis(96).numpy()


def intervals(k):
    boundaries=np.arange(k+1)*96//k
    return dict(groups=[dict(cols=list(range(int(i),int(j))),action=0)
                        for i,j in zip(boundaries,boundaries[1:])])


def select(data,fold,seed):
    folder=data.root/fold/str(seed)
    current=matrix(folder/"calibration.npz")
    previous=[]
    for path,digest in read(folder/"selection.json")["inputs"]["prior"].items():
        if sha(path)!=digest:
            raise ValueError("Changed historical calibration")
        previous.append(matrix(path))
    old=read_plans(folder)["plans"]["blend"]
    w=data.blocks[fold]
    ticks=np.asarray(w["p2"]+w["p3"],dtype=np.int64)
    if ticks[-1]+96>w["evaluation"][0]:
        raise ValueError("Calibration crosses evaluation")
    p,e=observations(data,folder,ticks)
    target=e@U
    plans={}
    for arm in NEW:
        ts=[]
        for c,t in enumerate(old):
            k=dict(single=1,equal_k=len(t["groups"]),pairs=48,columns=96)[arm]
            ts.append(rematch(intervals(k),current,previous,c)["new"])
        calibrate(ts,ticks,gather(p,ts),target)
        plans[arm]=[dict(groups=[{key:g[key] for key in ("cols","action","alpha","blend")}
                                for g in t["groups"]]) for t in ts]
    return plans


def score(data,fold,seed,plans):
    folder=data.root/fold/str(seed)
    ticks=np.asarray(data.blocks[fold]["evaluation"],dtype=np.int64)
    p,e=observations(data,folder,ticks)
    target=e@U
    n=len(ticks)
    base=np.square(e).mean((1,2))
    scores=[pd.DataFrame(dict(origin=ticks,arm="base",mse=base,mae=np.abs(e).mean((1,2)),
                              low=0.,mid=0.,high=0.))]
    for name,ts in plans.items():
        result=np.zeros((n,5))
        for start in range(0,len(ts),3):
            sl=slice(start,start+3)
            sub=ts[sl]
            raw=gather(p[:,sl],sub)
            w,_,_,_=replay(sub,ticks,raw,target[:,sl])
            _,owner=layout(sub)
            q=w[:,owner]*raw
            err=e[:,sl]-q@U.T
            g=q*(2*target[:,sl]-q)
            result[:,0]+=np.square(err).sum((1,2))
            result[:,1]+=np.abs(err).sum((1,2))
            for j,(l,r) in enumerate([(0,8),(8,32),(32,96)]):
                result[:,2+j]+=g[...,l:r].sum((1,2))
        result/=96*len(ts)
        np.testing.assert_allclose(base-result[:,0],result[:,2:].sum(1),atol=1e-10,rtol=0.)
        scores.append(pd.DataFrame(result,columns=["mse","mae","low","mid","high"]).assign(origin=ticks,arm=name))
    return pd.concat(scores,ignore_index=True).assign(fold=fold,seed=seed)


def run(task):
    start=time.perf_counter()
    d=Data(task)
    for lock in ("training_lock","policy_lock","evaluation"):
        verify(d.root/(lock+".json"))
    dest=OUT/task
    dest.mkdir(parents=True,exist_ok=True)
    paths=[Path(__file__).resolve().relative_to(Path.cwd()),*(Path(x+".py") for x in
           ("blend_policy","select_k","online_policy","k_policy","summarize_adaptive","summarize_blend")),
           *(d.root/(k+".json") for k in ("training_lock","policy_lock","evaluation"))]
    ident={p.as_posix():sha(p) for p in paths}
    files=dict(ident)
    for f in d.folds:
        for seed in SEEDS:
            path=dest/f"{f}_{seed}.json.gz"
            plans=select(d,f,seed)
            path.write_bytes(gzip.compress(json.dumps(plans,separators=(",",":"),allow_nan=False).encode(),mtime=0))
            files[path.as_posix()]=sha(path)
    write(dest/"plans.json",dict(files=files.copy()))
    frames=[]
    worst=0.
    for f in d.folds:
        ref=pd.read_csv(d.root/f/"origins.csv.gz")
        ref=ref[ref.arm.isin(REF)].copy()
        for seed in SEEDS:
            path=dest/f"{f}_{seed}.json.gz"
            plans=json.loads(gzip.decompress(path.read_bytes()))
            plans.update({k:v for k,v in read_plans(d.root/f/str(seed))["plans"].items() if k in REF})
            frames.append(score(d,f,seed,plans))
        p=pd.concat(frames[-len(SEEDS):],ignore_index=True)
        validate(p,f,d.blocks[f]["evaluation"],NEW+REF)
        key=["origin","arm","seed","fold"]
        a=p[p.arm.isin(REF)].set_index(key).sort_index()[["mse","mae"]]
        b=ref.set_index(key).sort_index()[["mse","mae"]]
        np.testing.assert_array_equal(a.index,b.index)
        np.testing.assert_allclose(a,b,atol=1e-9,rtol=0.)
        worst=max(worst,float((a-b).abs().max().max()))
        print(task,f,"scored",round(time.perf_counter()-start,1),flush=True)
    panel=pd.concat(frames,ignore_index=True)
    path=dest/"origins.csv.gz"
    panel.to_csv(path,index=False,compression=dict(method="gzip",mtime=0,compresslevel=2))
    files[path.as_posix()]=sha(path)
    files[(dest/"plans.json").as_posix()]=sha(dest/"plans.json")
    write(dest/"evaluation.json",dict(files=files,seconds=time.perf_counter()-start,max_replay_error=worst))


def summarize(tasks):
    parts=[]
    for task in tasks:
        dest=OUT/task
        verify(dest/"evaluation.json")
        panel=pd.read_csv(dest/"origins.csv.gz")
        tab={}
        for name,keys in LEVELS:
            group=keys+["arm"]
            tab[name]=aggregate(panel,keys).merge(panel.groupby(group,as_index=False)[["low","mid","high"]].mean(),
                                                  on=group,validate="one_to_one")
        effects=seed_effects(tab["by_fold_seed"],tab["by_seed"],PAIRS)
        ci,_=paired_intervals(panel,PAIRS,effects)
        st,loo=stability(effects,ci,PAIRS)
        tab.update(paired=ci.drop(columns="primary"),stability=st,leave_one_out=loo)
        parts.append({k:v.assign(task=task) for k,v in tab.items()})
    files={}
    for name in parts[0]:
        path=OUT/(name+".csv")
        pd.concat([p[name] for p in parts],ignore_index=True).to_csv(path,index=False)
        files[path.as_posix()]=sha(path)
    write(OUT/"summary_lock.json",dict(tasks=tasks,source=sha(__file__),files=files))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tasks",nargs="*")
    parser.add_argument("--summarize",action="store_true")
    args=parser.parse_args()
    tasks=args.tasks or TASKS
    if not set(tasks)<=set(TASKS):
        parser.error("Unknown task")
    torch.set_num_threads(1)
    with threadpool_limits(limits=1,user_api="blas"):
        if not args.summarize:
            for task in tasks:
                run(task)
        else:
            summarize(tasks)
