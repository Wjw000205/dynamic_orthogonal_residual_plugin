"""Within-task paired comparisons, without pooling stations or treating seeds as origins."""
import argparse
import numpy as np
import pandas as pd

from cross_geometry import ALL,REFERENCE,directory,folds
from cross_study import ROOT,SEEDS
from native import sha,write
from oci_study import read
from summarize_adaptive import seed_effects,paired_intervals
from train_gain import verify

KEY=["fold","seed","origin","arm"]
COMPARE=[("online","online_fixed_matched"),("online_ridge","online_fixed_ridge"),
         ("online","cal"),("online_ridge","cal_ridge"),("online_ridge","ridge_constant"),
         ("online_ridge","online"),("cal","cal_fixed"),("online","base"),("online_ridge","base"),
         ("online_fixed_matched","base"),("online_fixed_ridge","base"),("cal_ridge","base")]
FIXED={"online_fixed","online_fixed_ridge","online_fixed_matched"}


def load(task):
    d=directory(task)
    fixed=ROOT/"fixed"/task
    verify(d/"evaluation.json")
    chunks=[]
    for f in folds(task):
        a,b=[pd.read_csv(p/f/"origins.csv.gz",usecols=KEY+["mse","mae"]) for p in (d,fixed)]
        shared=b[~b.arm.isin(FIXED)].set_index(KEY).sort_index()
        np.testing.assert_allclose(shared,a.set_index(KEY).loc[shared.index],atol=1e-8,rtol=1e-7)
        z=pd.concat([a,b[b.arm.isin(FIXED)]],ignore_index=True)
        expected=read(d/f/"windows.json")["evaluation"]
        np.testing.assert_array_equal(np.sort(z.origin.unique()),expected)
        if (z.duplicated(KEY).any() or set(z.seed)!=set(SEEDS) or set(z.fold)!={f} or z.arm.nunique()!=16
                or len(z)!=len(expected)*len(SEEDS)*16):
            raise ValueError("Incomplete matched panel "+task+f)
        chunks.append(z)
    return pd.concat(chunks,ignore_index=True)


def aggregate(df,bounds,keys):
    g=df.groupby(keys+["arm"])
    out=g[["mse","mae"]].mean().join(g.origin.nunique().rename("n_origins")).reset_index()
    for metric in ["mse","mae"]:
        base=out[metric].where(out.arm=="base")
        ref=base.groupby([out[k] for k in keys]).transform("max") if keys else base.max()
        out[metric+"_gain"]=ref-out[metric]
        out[metric+"_gain_pct"]=100*(ref-out[metric])/ref
    # Same per-task denominator throughout. The original union excludes added fixed-online arms.
    for col in ["lower","upper","union_lower","union_upper"]:
        weighted=bounds[col]*bounds.n
        if keys:
            series=weighted.groupby([bounds[k] for k in keys]).sum()/bounds.groupby(keys).n.sum()
            out=out.merge(series.rename(col).reset_index(),on=keys,validate="many_to_one")
        else:
            out[col]=weighted.sum()/bounds.n.sum()
    for label,prefix in [("monthly",""),("union","union_")]:
        x=100*out.mse_gain/out[prefix+"lower"]
        y=100*out.mse_gain/out[prefix+"upper"]
        out[label+"_pct_min"]=np.minimum(x,y)
        out[label+"_pct_max"]=np.maximum(x,y)
    out.loc[out.arm.isin(FIXED),["union_pct_min","union_pct_max"]]=np.nan
    return out


def summarize(task):
    d=directory(task)
    df=load(task)
    bounds=pd.read_csv(d/("bounds_channels.csv" if task==REFERENCE else "bounds.csv"))
    tables={name:aggregate(df,bounds,keys) for name,keys in
            [("summary",[]),("by_seed",["seed"]),("by_fold",["fold"]),("by_fold_seed",["fold","seed"])]}
    pairs=[(a,b,m) for a,b in COMPARE for m in ["mse","mae"]]
    effects=seed_effects(tables["by_fold_seed"],tables["by_seed"],pairs)
    ci,runs=paired_intervals(df,pairs,effects)
    tables["paired"]=ci.drop(columns="primary")
    tables["runs"]=runs
    rows=[]
    for a,b,m in pairs:
        pair=effects[(effects.arm==a)&(effects.reference==b)&(effects.metric==m)]
        annual=pair[pair.fold=="all"].reference_minus_arm
        fold=pair[pair.fold!="all"].groupby("fold")[["reference_minus_arm","n_origins"]].mean()
        delta=fold.reference_minus_arm
        w=fold.n_origins
        loo=((delta*w).sum()-delta*w)/(w.sum()-w)
        r=ci[(ci.arm==a)&(ci.reference==b)&(ci.metric==m)&(ci.fold=="all")].iloc[0]
        np.testing.assert_allclose(annual.mean(),r.reference_minus_arm,atol=1e-11)
        rows.append(dict(arm=a,reference=b,metric=m,gain=annual.mean(),seed_wins=int((annual>0).sum()),
            fold_wins=int((delta>0).sum()),folds=len(delta),worst=delta.min(),loo_min=loo.min(),
            losses=" ".join(delta.index[delta<=0]),covered_origins=r.covered_origins,
            covered_lower=r.covered_lower,covered_upper=r.covered_upper,
            stable=bool((annual>0).all() and (delta>0).mean()>.5 and loo.min()>0)))
    tables["stability"]=pd.DataFrame(rows)
    return {k:v.assign(task=task) for k,v in tables.items()}


def main(tasks):
    parts=[summarize(t) for t in tasks]
    files={}
    for name in parts[0]:
        p=ROOT/(name+".csv")
        pd.concat([z[name] for z in parts],ignore_index=True).to_csv(p,index=False)
        files[p.as_posix()]=sha(p)
    write(ROOT/"summary_lock.json",dict(tasks=tasks,source=sha(__file__),files=files))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tasks",nargs="*")
    main(parser.parse_args().tasks or ALL)
