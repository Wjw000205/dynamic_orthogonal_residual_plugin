"""Exploratory: review incumbent neural actions only; retain existing ridge and off choices."""
import argparse
import copy
import gzip
import json
import os
import shutil

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from blend_data import Data,ROOT,TASKS,SEEDS
from blend_policy import calibrate,forward_block,projected,robust,variant,replay
from fit_calibration import matrix
from gain_runtime import read_plans
from k_policy import periods,pooled,layout,optimum,sums
from native import sha,write
from oci_study import read
from online_policy import H
from orthogonal_bands import cosine_basis
from select_k import observations,gather
from train_gain import verify

OUT=ROOT/"targeted"


def early_scores(d,v,w):
    if len(w)<2:
        return optimum(*pooled(d,v,w))[1]
    gains=[]
    for i in range(len(w)):
        keep=np.arange(len(w))!=i
        a,_=optimum(*pooled(d[keep],v[keep],w[keep]))
        gains.append(a*(d[i]+(1-a)*v[i]))
    return robust(np.asarray(gains),w)


def review(target,current,previous,c):
    left=[g["cols"][0] for g in target["groups"]]
    right=[g["cols"][-1]+1 for g in target["groups"]]
    def stats(final):
        d,v,w=periods(current,previous,c,final)
        return sums(d,left,right),np.maximum(0.,sums(v,left,right)),w
    early=stats(False)
    best=early_scores(*early).argmax(0)
    fallback=early_scores(early[0][:,:5],early[1][:,:5],early[2]).argmax(0)
    start=optimum(*pooled(*early))[0]
    end=optimum(*pooled(*stats(True)))[0]
    g,n=zip(*(forward_block(*projected(r,c,left,right)) for r in [current,*previous]))
    w=np.minimum(n,5.)*.7**np.arange(len(n))
    groups=[]
    for i,old in enumerate(target["groups"]):
        j=old["action"]
        if j!=best[i]:
            raise ValueError("Incumbent decision differs from early reconstruction")
        diff=np.array([a[j,i]-a[fallback[i],i] for a in g])
        valid=w>0
        ok=bool(valid[0] and valid.sum()>=2 and diff[0]>0 and (diff[valid]>0).mean()>.5
                and robust(diff[valid],w[valid])>0)
        action=int(fallback[i]) if j>=5 and not ok else j
        groups.append(dict(cols=old["cols"],original_action=j,action=action,
                           gate_prior=float(start[action,i]),alpha=float(end[action,i]),
                           fallback=int(fallback[i]),advantage=diff.tolist(),weight=w.tolist()))
    return dict(groups=groups)


def link(src,dst):
    if not dst.exists():
        try:
            os.link(src,dst)
        except OSError:
            shutil.copyfile(src,dst)
    if sha(src)!=sha(dst):
        raise ValueError("Mismatched weights")


def prepare(data):
    root=OUT/data.task
    lock=data.root/"policy_lock.json"
    verify(lock)
    files={p.as_posix():sha(p) for p in [lock,OUT/"protocol.json"]}
    files["targeted_blend.py"]=sha("targeted_blend.py")
    for f in data.folds:
        w=data.blocks[f]
        for seed in SEEDS:
            folder=data.root/f/str(seed)
            m=read_plans(folder)
            current=matrix(folder/"calibration.npz")
            prev=[matrix(p) for p in read(folder/"selection.json")["inputs"]["prior"]]
            old=m["plans"]["blend_only"]
            fixed=m["plans"]["fixed"]
            ticks=np.asarray(w["p2"]+w["p3"],dtype=np.int64)
            pred,error=observations(data,folder,ticks)
            target=error@cosine_basis(H).numpy()
            plans={"old_live":variant(old,"always"),"old_constant":variant(old,"constant"),
                   "fixed_only":copy.deepcopy(fixed)}
            for key,base in [("targeted",old),("fixed_targeted",fixed)]:
                plans[key]=[review(t,current,prev,c) for c,t in enumerate(base)]
            for key in ("fixed_only","targeted","fixed_targeted"):
                t=plans[key]
                calibrate(t,ticks,gather(pred,t),target)
            m["plans"]=plans
            dest=root/f/str(seed)
            dest.mkdir(parents=True,exist_ok=True)
            link(folder/"heads.pt",dest/"heads.pt")
            link(folder.parent/"ridge.pt",dest.parent/"ridge.pt")
            path=dest/"plans.json.gz"
            path.write_bytes(gzip.compress(json.dumps(m,allow_nan=False,separators=(",",":")).encode(),mtime=0))
            for p in (path,dest/"heads.pt",dest.parent/"ridge.pt"):
                files[p.as_posix()]=sha(p)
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
            plans=read_plans(root/f/str(seed))["plans"]
            p,e=observations(data,data.root/f/str(seed),ticks)
            target=e@u
            for name,t in plans.items():
                raw=gather(p,t)
                groups,owner=layout(t)
                w,_,c,v=replay(t,ticks,raw,target)
                gain=(w*(2*c-w*v)).mean(0)/H
                err=e-(raw*w[:,owner])@u.T
                mse=np.square(err).mean((1,2))
                np.testing.assert_allclose(np.square(e).mean()-mse.mean(),gain.sum()/data.c,atol=1e-10)
                frames.append(pd.DataFrame(dict(fold=f,seed=seed,origin=ticks,arm=name,mse=mse,mae=np.abs(err).mean((1,2)))))
                i=0
                for ch,plan in zip(data.channels,t):
                    for k,g in enumerate(plan["groups"]):
                        parts.append(dict(fold=f,seed=seed,channel=ch,slot=k,n=len(ticks),arm=name,
                            original=g.get("original_action",g["action"]),action=g["action"],blend=g["blend"],gain=gain[i]))
                        i+=1
            del p
        print(task,f,"targeted scored",flush=True)
    files={str(root/"policy_lock.json"):sha(root/"policy_lock.json")}
    for name,frame in [("origins",pd.concat(frames,ignore_index=True)),("groups",pd.DataFrame(parts))]:
        path=root/(name+".csv.gz")
        frame.to_csv(path,index=False,compression=dict(method="gzip",mtime=0))
        files[path.as_posix()]=sha(path)
    write(root/"evaluation.json",dict(files=files))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tasks",nargs="+",choices=TASKS)
    torch.set_num_threads(1)
    with threadpool_limits(limits=1,user_api="blas"):
        for task in parser.parse_args().tasks:
            run(task)
