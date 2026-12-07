"""Exploratory veto diagnostic using only the latest pre-evaluation forward-validation score.

Exact MSE effect from orthogonal additivity. No deployed plans are changed.
"""
import numpy as np
import pandas as pd

from audit_blend_geometry import OUT
from blend_data import ROOT,TASKS,SEEDS
from gain_runtime import read_plans
from native import write,sha
from oci_study import read
from train_gain import verify


def run(task):
    root=ROOT/task
    verify(root/"policy_lock.json")
    verify(root/"evaluation.json")
    rows=[]
    for f in read(root/"policy_lock.json")["folds"]:
        # Fix every veto before reading the scored group effects.
        decisions=[]
        for seed in SEEDS:
            m=read_plans(root/f/str(seed))
            for channel,target in zip(m["channels"],m["plans"]["blend"]):
                for slot,g in enumerate(target["groups"]):
                    j=g["action"]
                    value=g["block_gain"][0][j]
                    decisions.append(dict(seed=seed,channel=channel,slot=slot,action=j,
                        first=g["cols"][0],last=g["cols"][-1],recent=value,score=g["forward_score"][j],
                        veto=bool(j and g["block_weight"][0]>0 and value<0)))
        groups=pd.read_csv(root/f/"groups.csv.gz").query("arm=='blend'")
        z=groups.merge(pd.DataFrame(decisions),on=["seed","channel","slot"],validate="one_to_one")
        if len(z)!=len(groups):
            raise ValueError("Unmatched slots")
        panel=pd.read_csv(root/f/"origins.csv.gz")
        for seed,v in z.groupby("seed"):
            s=panel[panel.seed==seed].groupby("arm").mse.mean()
            gain=v.gain/len(m["channels"])
            np.testing.assert_allclose(gain.sum(),s.base-s.blend,atol=1e-10)
            saved=-gain[v.veto].clip(upper=0).sum()
            lost=gain[v.veto].clip(lower=0).sum()
            new=s.blend-saved+lost
            np.testing.assert_allclose(s.base-new,gain[~v.veto].sum(),atol=1e-10)
            rows.append(dict(task=task,fold=f,seed=seed,n=int(v.n.iloc[0]),base=s.base,blend=s.blend,
                             veto_mse=new,saved=saved,lost=lost,improvement=s.blend-new,closed=v.veto.sum(),
                             harmful_closed=(v.veto&(v.gain<0)).sum(),active=(v.action!=0).sum()))
        z[["seed","channel","slot","action","first","last","recent","score","veto","gain"]].to_csv(
            OUT/f"{task}_{f}_veto.csv.gz",index=False,compression=dict(method="gzip",mtime=0))
    return rows


def main():
    df=pd.DataFrame([r for t in TASKS for r in run(t)])
    rows=[]
    for task,z in df.groupby("task"):
        a={k:np.average(z[k],weights=z.n) for k in ("base","blend","veto_mse","saved","lost","improvement")}
        v=z.improvement*z.n
        seeds=v.groupby(z.seed).sum()
        folds=v.groupby(z.fold).sum()
        loo=(v.sum()-folds)/(z.n.sum()-z.n.groupby(z.fold).sum())
        rows.append(dict(task=task,**a,closed=z.closed.sum(),harmful_closed=z.harmful_closed.sum(),
            seed_wins=int((seeds>0).sum()),fold_wins=int((folds>0).sum()),folds=len(folds),loo_min=loo.min(),
            stable=bool((seeds>0).all() and (folds>0).mean()>.5 and loo.min()>0)))
    df.to_csv(OUT/"veto_by_fold_seed.csv",index=False)
    pd.DataFrame(rows).to_csv(OUT/"veto_summary.csv",index=False)
    paths=[*OUT.glob("*_veto.csv.gz"),OUT/"veto_by_fold_seed.csv",OUT/"veto_summary.csv"]
    write(OUT/"veto_lock.json",dict(source=sha(__file__),files={p.as_posix():sha(p) for p in paths}))


if __name__=="__main__":
    main()
