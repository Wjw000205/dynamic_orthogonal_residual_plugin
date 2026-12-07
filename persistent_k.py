"""Exploratory cross-block cut support constraint, using only previous unfiltered proposals."""
import argparse
import gzip
import json
import os
import shutil

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from fit_calibration import matrix
from gain_runtime import read_plans
from k_data import ROOT,TASKS,SEEDS,Data
from k_policy import LEFT,RIGHT,H,PENALTY,periods,interval_scores,pooled,optimum,partition,decisions,layout,replay
from native import sha,write
from oci_study import read
from orthogonal_bands import cosine_basis
from select_k import observations,gather
from train_gain import verify

OUT=ROOT/"persistence"


def support(previous):
    positions=np.arange(H+1)
    if not previous:
        return np.ones(H+1)
    counts=np.zeros(H+1)
    for edges in previous:
        counts+=np.isin(positions[:,None]+[-1,0,1],edges[1:-1]).any(1)
    counts[[0,H]]=len(previous)
    return counts/len(previous)


def select(current,older,channel,previous):
    early=periods(current,older,channel)
    score,_,apparent,neff=interval_scores(*early)
    single=apparent[:,RIGHT==LEFT+1].max(0)
    positive=single[single>1e-14]
    fee=float(PENALTY*np.median(positive)/np.sqrt(neff)) if len(positive) else 0.
    best=score.max(0)
    proposal=partition(best,fee)
    fraction=support(previous)
    # Any path with an unsupported right endpoint loses to the single full interval.
    excluded=-1.-H*(1.+np.abs(best).max()+fee)
    cuts=partition(np.where(fraction[RIGHT]>=.5,best,excluded),fee)
    if min(fraction[cuts])<.5:
        raise ValueError("Unconfirmed cut")
    initial=pooled(*early)
    final=pooled(*periods(current,older,channel,final=True))
    groups=[]
    for a,b in zip(cuts,cuts[1:]):
        ix=np.flatnonzero((LEFT==a)&(RIGHT==b))[0]
        j=int(score[:,ix].argmax())
        def scale(pair):
            return float(optimum(*(x[j,a:b].sum() for x in pair))[0]) if j else 0.
        groups.append(dict(cols=list(range(a,b)),action=j,alpha=scale(final),gate_prior=scale(initial),
                           online=False,right_support=float(fraction[b])))
    return proposal,dict(groups=groups,split_fee=fee,proposed=proposal)


def share(src,dst):
    if not dst.exists():
        try:
            os.link(src,dst)
        except OSError:
            shutil.copyfile(src,dst)
    if sha(src)!=sha(dst):
        raise ValueError("Wrong shared weights")


def prepare(data):
    root=OUT/data.task
    lock=data.root/"policy_lock.json"
    verify(lock)
    verify(data.root/"training_lock.json")
    files={p.as_posix():sha(p) for p in [lock,OUT/"protocol.json"]}
    files["persistent_k.py"]=sha("persistent_k.py")
    past=[]
    history={seed:[] for seed in SEEDS}
    for f,w in data.blocks.items():
        for seed in SEEDS:
            folder=data.root/f/str(seed)
            current=matrix(folder/"calibration.npz")
            older=[matrix(data.root/h/str(seed)/"calibration.npz") for h in reversed(past[-3:])]
            proposals,targets=[],[]
            for c in range(data.c):
                proposal,t=select(current,older,c,[q[c] for q in history[seed][-3:]])
                proposals.append(proposal)
                targets.append(t)
            history[seed].append(proposals)
            if f not in data.folds:
                continue
            m=read_plans(folder)
            for original,proposal in zip(m["plans"]["adaptive"],proposals):
                if [0]+[g["cols"][-1]+1 for g in original["groups"]]!=proposal:
                    raise ValueError("Unconstrained proposal differs from primary")
            ticks=np.array(w["p2"]+w["p3"],dtype=np.int64)
            p,e=observations(data,folder,ticks)
            decisions(targets,ticks,gather(p,targets),e@cosine_basis(H).numpy())
            m["plans"]={"persistent":targets}
            m["prior_blocks"]=past[-3:]
            dst=root/f/str(seed)
            dst.mkdir(parents=True,exist_ok=True)
            share(folder/"heads.pt",dst/"heads.pt")
            share(folder.parent/"ridge.pt",dst.parent/"ridge.pt")
            path=dst/"plans.json.gz"
            path.write_bytes(gzip.compress(json.dumps(m,allow_nan=False).encode(),mtime=0))
            for p in (path,dst/"heads.pt",dst.parent/"ridge.pt"):
                files[p.as_posix()]=sha(p)
        past.append(f)
    write(root/"policy_lock.json",dict(files=files))


def run(task):
    data=Data(task)
    root=OUT/task
    prepare(data)
    verify(root/"policy_lock.json")
    u=cosine_basis(H).numpy()
    frames,parts=[],[]
    for f in data.folds:
        ticks=np.asarray(data.blocks[f]["evaluation"],dtype=np.int64)
        for seed in SEEDS:
            targets=read_plans(root/f/str(seed))["plans"]["persistent"]
            groups,owner=layout(targets)
            p,error=observations(data,data.root/f/str(seed),ticks)
            raw=gather(p,targets)
            del p
            w,c,v=replay(targets,ticks,raw,error@u)
            err=error-(raw*w[:,owner])@u.T
            gain=w*(2*c-w*v)/H
            mse=np.square(err).mean((1,2))
            np.testing.assert_allclose(np.square(error).mean((1,2))-mse,gain.sum(1)/data.c,atol=1e-10)
            frames.append(pd.DataFrame(dict(fold=f,seed=seed,origin=ticks,arm="persistent",mse=mse,mae=np.abs(err).mean((1,2)))))
            for channel,t in zip(data.channels,targets):
                parts.append(dict(fold=f,seed=seed,channel=channel,K=len(t["groups"]),proposal_K=len(t["proposed"])-1,
                    online=sum(g["online"] for g in t["groups"]),cuts=" ".join(str(g["cols"][-1]+1) for g in t["groups"][:-1])))
        print(task,f,"persistent scored",flush=True)
    path=root/"origins.csv.gz"
    pd.concat(frames,ignore_index=True).to_csv(path,index=False,compression=dict(method="gzip",mtime=0))
    q=root/"partitions.csv"
    pd.DataFrame(parts).to_csv(q,index=False)
    write(root/"evaluation.json",dict(files={p.as_posix():sha(p) for p in (root/"policy_lock.json",path,q)}))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tasks",nargs="+",choices=TASKS)
    torch.set_num_threads(1)
    with threadpool_limits(limits=1,user_api="blas"):
        for task in parser.parse_args().tasks:
            run(task)
