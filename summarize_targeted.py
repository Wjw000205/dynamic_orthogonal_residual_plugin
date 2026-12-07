"""Paired follow-up after primary ETTh1 evaluation. No change to primary selection."""
import numpy as np
import pandas as pd

from blend_data import ROOT,TASKS,SEEDS
from native import sha,write
from oci_study import read
from summarize_adaptive import seed_effects,paired_intervals
from summarize_blend import aggregate,stability
from targeted_blend import OUT
from train_gain import verify

LEVELS=[("summary",[]),("by_seed",["seed"]),("by_fold",["fold"]),("by_fold_seed",["fold","seed"])]
PAIRS=[("targeted",a) for a in ["base","adaptive","blend","blend_only","fixed_targeted","old_live",
                              "online","online_ridge","online_fixed_matched"]]
PAIRS+=[("blend_only",a) for a in ["base","adaptive","fixed_only","old_live","old_constant",
                                    "online","online_ridge","online_fixed_matched"]]
PAIRS+=[("fixed_only","fixed"),("fixed_targeted","fixed_only")]
CONTRASTS=[(a,b,m) for a,b in PAIRS for m in ("mse","mae")]


def summarize(task):
    root=ROOT/task
    d=OUT/task
    verify(root/"evaluation.json")
    verify(root/"controls.json")
    verify(d/"evaluation.json")
    verify(d/"policy_lock.json")
    panel=[pd.read_csv(d/"origins.csv.gz")]
    original=[]
    for f in read(root/"policy_lock.json")["folds"]:
        panel.append(pd.read_csv(root/f/"origins.csv.gz"))
        panel.append(pd.read_csv(root/f/"controls.csv.gz").query("arm!='base'"))
        original.append(pd.read_csv(root/f/"groups.csv.gz"))
    df=pd.concat(panel,ignore_index=True)
    keys=["fold","seed","origin"]
    if df.duplicated(keys+["arm"]).any() or not (df.groupby(keys).size()==df.arm.nunique()).all():
        raise ValueError("Unmatched origin panel")
    tables={name:aggregate(df,by) for name,by in LEVELS}
    effects=seed_effects(tables["by_fold_seed"],tables["by_seed"],CONTRASTS)
    ci,_=paired_intervals(df,CONTRASTS,effects)
    st,loo=stability(effects,ci,CONTRASTS)
    tables.update(paired=ci.drop(columns="primary"),stability=st,leave_one_out=loo)
    src=pd.concat(original,ignore_index=True)
    new=pd.read_csv(d/"groups.csv.gz")
    k=["fold","seed","channel","slot"]
    old=src[src.arm=="blend_only"].set_index(k).sort_index()
    sel=new[new.arm=="targeted"].set_index(k).sort_index()
    if not sel.index.equals(old.index) or ((sel.original<5)&(sel.action!=sel.original)).any():
        raise ValueError("Unexpected incumbent change")
    same=sel.action==sel.original
    np.testing.assert_allclose(old.gain[same],sel.gain[same],atol=1e-10)
    scale=sel.n/(len(SEEDS)*df.origin.nunique()*src.channel.nunique())
    changed=pd.DataFrame(dict(original=sel.original,action=sel.action,before=scale*old.gain,
                         after=scale*sel.gain,delta=scale*(sel.gain-old.gain),groups=1))
    tables["switches"]=changed.groupby(["original","action"],as_index=False).sum()
    means=tables["summary"].set_index("arm").mse
    np.testing.assert_allclose(changed.delta.sum(),means.blend_only-means.targeted,atol=1e-10)
    return {k:v.assign(task=task) for k,v in tables.items()}


def main():
    results=[summarize(t) for t in TASKS]
    files={}
    for name in results[0]:
        path=OUT/(name+".csv")
        pd.concat([r[name] for r in results],ignore_index=True).to_csv(path,index=False)
        files[path.as_posix()]=sha(path)
    write(OUT/"summary_lock.json",dict(source=sha(__file__),files=files))


if __name__=="__main__":
    main()
