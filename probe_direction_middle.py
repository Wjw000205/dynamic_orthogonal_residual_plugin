"""ETTh1 development probe. Force the fixed middle challenger without selecting on evaluation."""
import copy

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

import direction_policy as policy
from direction_study import ROOT, U, Data, DEVICE, SEEDS, TASKS, direction_heads, read_plans, samples
from k_policy import layout, moments
from native import sha, write
from train_gain import verify


def probe(d,f,seed):
    folder = ROOT/d.task/f/str(seed)
    w = d.blocks[f]
    model = direction_heads.load(folder/"experts.pt",DEVICE)
    plans = read_plans(folder)["plans"]
    forced = copy.deepcopy(plans["rematch"])
    groups,owner = layout(forced)
    ids = np.arange(len(groups))
    middle = np.isin(ids,owner[:,8:32])
    chosen = np.array([g["action"]==7 for g in layout(plans["full"])[0]])
    for j,g in enumerate(groups):
        if middle[j]:
            g["fallback"],g["action"] = g["action"],7
    stats,weights = [],[]
    for i in range(4):
        ticks = np.asarray(w["p"+str(i)],dtype=np.int64)
        if not len(ticks):
            stats.append(np.zeros((2,len(groups))))
        else:
            p,e = samples(d,model,ticks)
            raw = policy.gather(p,forced)
            stats.append(np.stack(moments(raw,e@U,owner)).mean(1))
        weights.append(min(1.,len(ticks)/96)*policy.CONFIG["decay"]**(3-i))
    stats = np.stack(stats)
    direction,energy = policy._prior(stats[:,0],stats[:,1],np.array(weights))
    for i,g in enumerate(groups):
        g.update(direction=direction[i],energy=energy[i])
    ticks = np.array(w["evaluation"])
    p,e = samples(d,model,ticks)
    y = e@U
    q,_ = policy.replay(forced,ticks,p,y)
    original,_ = policy.replay(plans["rematch"],ticks,p,y)
    executed,_ = policy.replay(plans["full"],ticks,p,y)
    np.testing.assert_allclose(executed,np.where(chosen[owner],q,original),atol=1e-10,rtol=0)
    def gain(z):
        c,v = moments(z,y,owner)
        return (2*c-v).mean(0)/(96*d.c)
    raw = policy.gather(p,forced)
    c,v = (a.mean(0) for a in moments(raw,y,owner))
    a = np.clip(np.divide(c,v,out=np.zeros_like(c),where=v>1e-18),0,1)
    oracle = a*(2*c-a*v)/(96*d.c)
    left = np.array([g["cols"][0] for g in groups])
    right = np.array([g["cols"][-1]+1 for g in groups])
    channels = np.repeat(d.channels,[len(t["groups"]) for t in forced])
    return pd.DataFrame(dict(task=d.task,fold=f,seed=seed,channel=channels,left=left,right=right,
                             chosen=chosen,rematch=gain(original),forced=gain(q),full=gain(executed),
                             forced_static_oracle=oracle))[middle]


def main():
    torch.set_num_threads(1)
    frames = []
    files = {p:sha(p) for p in ("probe_direction_middle.py","direction_policy.py")}
    for task in sorted(TASKS):
        if task.startswith("ETTh1"):
            lock = ROOT/task/"evaluation.json"
            verify(lock)
            files[lock.as_posix()] = sha(lock)
            d = Data(task)
            for f in d.folds:
                frames.extend(probe(d,f,s) for s in SEEDS)
    path = ROOT/"middle_probe.csv"
    pd.concat(frames).to_csv(path,index=False)
    files[path.as_posix()] = sha(path)
    write(ROOT/"middle_probe_lock.json",dict(files=files))


if __name__=="__main__":
    with threadpool_limits(limits=1,user_api="blas"):
        main()
