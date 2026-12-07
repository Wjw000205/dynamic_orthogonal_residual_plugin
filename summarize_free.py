"""Compare the exploratory fully movable cuts with paired fixed, anchored and base predictions."""
import numpy as np
import pandas as pd

from cross_geometry import ALL,directory,folds
from cross_study import ROOT
from free_cuts import OUT
from native import sha,write
from summarize_adaptive import paired_intervals,seed_effects
from train_gain import verify


def run(tasks):
    tables={}
    def add(key,part):
        tables.setdefault(key,[]).append(part.assign(task=task))
    for task in tasks:
        folder=OUT/task
        verify(folder/"evaluation.json")
        edges=pd.read_csv(folder/"boundaries.csv")
        cuts=[f"cut{i}" for i in range(1,7)]
        add("boundaries_summary",pd.DataFrame([dict(cut=k,median=edges[k].median(),q25=edges[k].quantile(.25),
            q75=edges[k].quantile(.75),minimum=edges[k].min(),maximum=edges[k].max(),
            transition_changed=(edges.cut4!=8).mean(),retains_any_split_at_8=(edges[cuts]==8).any(axis=1).mean(),
            strictly_better_fit=(edges.extra_calibration_gain>1e-12).mean()) for k in cuts]))
        ref=ROOT/"fixed"/task
        fixed=pd.concat([pd.read_csv(ref/f/"origins.csv.gz") for f in folds(task)])
        fixed=fixed[fixed.arm.isin(["online_fixed_ridge","online_ridge"])]
        base=pd.concat([pd.read_csv(directory(task)/f/"origins.csv.gz") for f in folds(task)])
        base=base[base.arm=="base"].assign(low=0.,high=0.)
        panel=pd.concat([pd.read_csv(folder/"origins.csv.gz"),fixed,base,
                         pd.read_csv(ROOT/"cuts"/task/"origins.csv.gz").assign(arm="cuts")],ignore_index=True)
        keys=["fold","seed","origin"]
        if panel.arm.isna().any() or panel.duplicated(keys+["arm"]).any() or not (panel.groupby(keys).size()==5).all():
            raise ValueError("Unmatched origins")
        base_mse=panel.mse.where(panel.arm=="base").groupby([panel[k] for k in keys]).transform("max")
        np.testing.assert_allclose(base_mse-panel.mse,panel.low+panel.high,atol=1e-9)
        parts={}
        for name,by in [("summary",[]),("by_seed",["seed"]),("by_fold",["fold"]),("by_fold_seed",["fold","seed"])]:
            g=panel.groupby(by+["arm"])
            parts[name]=g[["mse","mae","low","high"]].mean().join(g.origin.nunique().rename("n_origins")).reset_index()
            add(name,parts[name])
        refs=["base","online_fixed_ridge","cuts","online_ridge"]
        pairs=[("free",r,m) for r in refs for m in ("mse","mae")]
        effects=seed_effects(parts["by_fold_seed"],parts["by_seed"],pairs)
        ci,_=paired_intervals(panel,pairs,effects)
        add("paired",ci.drop(columns="primary"))
        rows=[]
        total=parts["summary"].set_index("arm")
        for ref in refs:
            e=effects[(effects.reference==ref)&(effects.metric=="mse")]
            seeds=e[e.fold=="all"].reference_minus_arm
            f=e[e.fold!="all"].groupby("fold")[["reference_minus_arm","n_origins"]].mean()
            d,w=f.reference_minus_arm,f.n_origins
            loo=((d*w).sum()-d*w)/(w.sum()-w)
            rows.append(dict(reference=ref,gain=seeds.mean(),mae_gain=total.mae[ref]-total.mae.free,
                low_gain=total.low.free-total.low[ref],high_gain=total.high.free-total.high[ref],
                seed_wins=int((seeds>0).sum()),fold_wins=int((d>0).sum()),folds=len(f),loo_min=loo.min(),
                losses=" ".join(d.index[d<=0]),stable=bool((seeds>0).all() and (d>0).mean()>.5 and loo.min()>0)))
        add("stability",pd.DataFrame(rows))
    files={}
    for name,frames in tables.items():
        path=OUT/(name+".csv")
        pd.concat(frames,ignore_index=True).to_csv(path,index=False)
        files[path.as_posix()]=sha(path)
    write(OUT/"summary_lock.json",dict(tasks=tasks,source=sha(__file__),files=files))


if __name__=="__main__":
    run(ALL)
