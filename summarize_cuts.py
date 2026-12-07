"""Audit data-selected contiguous boundaries against the matched seven-group control."""
from itertools import combinations

import numpy as np
import pandas as pd

from cross_cuts import OUT
from cross_geometry import ALL, directory, folds
from cross_study import ROOT
from native import sha, write
from summarize_adaptive import paired_intervals,seed_effects
from train_gain import verify


def summarize(tasks):
    frames,edges,comparisons=[],{},[]
    for task in tasks:
        verify(OUT/task/"evaluation.json")
        d=pd.read_csv(OUT/task/"boundaries.csv")
        edges[task]=d.set_index(["fold","seed","position","band"]).sort_index()
        folder=ROOT/"fixed"/task
        ref=pd.concat([pd.read_csv(folder/f/"origins.csv.gz") for f in folds(task)])
        ref=ref[ref.arm.isin(["online_fixed_ridge","online_ridge"])]
        new=pd.read_csv(OUT/task/"origins.csv.gz").assign(arm="cuts")
        key=["fold","seed","origin"]
        old=ref[ref.arm=="online_fixed_ridge"]
        pair=new.merge(old,on=key,validate="one_to_one",suffixes=("_new","_old"))
        if len(pair)!=len(new) or len(pair)!=len(old):
            raise ValueError("Unmatched comparison")
        np.testing.assert_allclose(pair.mse_old-pair.mse_new,
            pair.low_new-pair.low_old+pair.high_new-pair.high_old,atol=1e-9,rtol=0)
        frames.append(pd.concat([new,ref],ignore_index=True).assign(task=task))
    for a,b in combinations(tasks,2):
        if a.split("_")[0]!=b.split("_")[0]:
            continue
        x,y=edges[a],edges[b]
        if not x.index.equals(y.index):
            raise ValueError("Unmatched channels")
        for band,z in (x.edges!=y.edges).groupby(level="band"):
            comparisons.append(dict(task=a,other=b,band=band,n=len(z),fraction_changed=z.mean()))
    rows=[]
    for task,frame in edges.items():
        for band,sub in frame.groupby(level="band"):
            cuts=np.asarray([list(map(int,s.split()))[1:-1] for s in sub.edges])
            fixed=[1,2,3] if band=="low" else [16,32]
            for j,column in enumerate(cuts.T):
                rows.append(dict(task=task,band=band,cut=j+1,original=fixed[j],median=np.median(column),
                    q25=np.quantile(column,.25),q75=np.quantile(column,.75),min=column.min(),max=column.max(),
                    changed=(column!=fixed[j]).mean(),any_changed=(cuts!=fixed).any(axis=1).mean(),
                    unique_partitions=sub.edges.nunique(),most_common=sub.edges.mode().iloc[0],
                    improved_calibration=(sub.calibration_gain>sub.fixed_calibration_gain+1e-12).mean()))
    panel=pd.concat(frames,ignore_index=True)
    out={"boundaries_summary":pd.DataFrame(rows),"paired_boundaries":pd.DataFrame(comparisons)}
    for name,keys in [("summary",[]),("by_seed",["seed"]),("by_fold",["fold"]),("by_fold_seed",["fold","seed"])]:
        g=panel.groupby(["task",*keys,"arm"])
        out[name]=g[["mse","mae","low","high"]].mean().join(g.origin.nunique().rename("n_origins")).reset_index()
    stats,intervals=[],[]
    for task in tasks:
        def part(key):
            return out[key][out[key].task==task]
        targets=["online_fixed_ridge","online_ridge"]
        pairs=[("cuts",ref,metric) for ref in targets for metric in ("mse","mae")]
        effects=seed_effects(part("by_fold_seed"),part("by_seed"),pairs)
        ci,_=paired_intervals(panel[panel.task==task],pairs,effects)
        intervals.append(ci.drop(columns="primary").assign(task=task))
        total=part("summary").set_index("arm")
        for ref in targets:
            e=effects[(effects.reference==ref)&(effects.metric=="mse")]
            seed=e[e.fold=="all"].reference_minus_arm
            f=e[e.fold!="all"].groupby("fold")[["reference_minus_arm","n_origins"]].mean()
            delta,w=f.reference_minus_arm,f.n_origins
            loo=((delta*w).sum()-delta*w)/(w.sum()-w)
            stats.append(dict(task=task,reference=ref,mse_gain=seed.mean(),mae_gain=total.mae[ref]-total.mae.cuts,
                low_gain=total.low.cuts-total.low[ref],high_gain=total.high.cuts-total.high[ref],
                seed_wins=int((seed>0).sum()),fold_wins=int((delta>0).sum()),folds=len(f),loo_min=loo.min(),
                stable=bool((seed>0).all() and (delta>0).mean()>.5 and loo.min()>0)))
    out.update(stability=pd.DataFrame(stats),paired=pd.concat(intervals,ignore_index=True))
    files={}
    for name,frame in out.items():
        p=OUT/(name+".csv")
        frame.to_csv(p,index=False)
        files[p.as_posix()]=sha(p)
    write(OUT/"summary_lock.json",dict(source=sha(__file__),tasks=tasks,files=files))


if __name__=="__main__":
    summarize(ALL)
