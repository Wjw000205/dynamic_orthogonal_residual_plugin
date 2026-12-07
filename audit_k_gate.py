"""Exploratory sensitivity to unequal numbers of settled validation origins per time bin.

Use the stored pre-evaluation bin means for each decision. Evaluate its MSE using
orthogonality and the already executed static/always group contributions.
"""
import numpy as np
import pandas as pd

from gain_runtime import read_plans
from k_data import ROOT,TASKS,SEEDS
from native import sha,write
from oci_study import read
from online_policy import settled
from train_gain import verify


def counts(w):
    t=np.array(w["p2"]+w["p3"],dtype=np.int64)
    if not len(t):
        return np.array([],int)
    t=t[settled(t,np.ones(len(t)))>0]
    if not len(t):
        return np.array([],int)
    return np.unique(4*(t-t[0])//(t[-1]-t[0]+1),return_counts=True)[1]


def choose(vals,weights):
    if len(weights)<2:
        return False
    mean=np.average(vals,weights=weights)
    std=np.sqrt(np.average((vals-mean)**2,weights=weights))
    return bool(np.average(vals>0,weights=weights)>=.5 and mean-.5*std>0)


def analyze(task):
    root=ROOT/task
    verify(root/"evaluation.json")
    rows=[]
    for f in read(root/"policy_lock.json")["folds"]:
        bins=counts(read(root/f/"windows.json"))
        g=pd.read_csv(root/f/"groups.csv.gz")
        p=pd.read_csv(root/f/"origins.csv.gz")
        for seed in SEEDS:
            m=read_plans(root/f/str(seed))
            keys=["channel","slot"]
            use={}
            for ch,t in zip(m["channels"],m["plans"]["adaptive"]):
                for j,group in enumerate(t["groups"]):
                    vals=np.asarray(group["validation_bins"])
                    if len(vals)!=len(bins) or (group["action"]!=0 and choose(vals,np.ones(len(bins))))!=group["online"]:
                        raise ValueError("Could not replay original gate")
                    use[ch,j]=bool(group["action"] and choose(vals,bins))
            a,b=[g[(g.arm==name)&(g.seed==seed)].set_index(keys).sort_index() for name in ("adaptive","always")]
            new=np.array([use[k] for k in a.index])
            change=np.where(new,b.gain,a.static_gain)-a.gain
            scores=p[p.seed==seed].groupby("arm").mse.mean()
            gain=change.sum()/len(m["channels"])
            rows.append(dict(task=task,fold=f,seed=seed,n=int(a.n.iloc[0]),bins=" ".join(map(str,bins)),
                groups=len(a),changed=int((new!=a.online).sum()),enabled=int(new.sum()),old_enabled=int(a.online.sum()),
                adaptive=scores.adaptive,always=scores["always"],weighted=scores.adaptive-gain,gain=gain))
    return pd.DataFrame(rows)


def main():
    frames=pd.concat([analyze(t) for t in TASKS],ignore_index=True)
    paths=[ROOT/"gate_sensitivity.csv",ROOT/"gate_sensitivity_summary.csv"]
    frames.to_csv(paths[0],index=False)
    rows=[]
    for task,g in frames.groupby("task"):
        vals={k:np.average(g[k],weights=g.n) for k in ["adaptive","always","weighted","gain"]}
        rows.append(dict(task=task,groups=g.groups.sum(),changed=g.changed.sum(),
                         positive_folds=int((g.groupby("fold").gain.mean()>0).sum()),**vals))
    pd.DataFrame(rows).to_csv(paths[1],index=False)
    write(ROOT/"gate_sensitivity_lock.json",dict(source=sha(__file__),files={p.as_posix():sha(p) for p in paths}))


if __name__=="__main__":
    main()
