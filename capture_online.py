"""Common 2025 denominators and additive diagnostics. This script never selects a forecast."""
import numpy as np
import pandas as pd

from native import sha, write
from oci_study import read
from online_data import ROOT, PLAN
from train_gain import verify

KEY=["fold","seed","channel"]
SOURCES=sorted({s for s,_ in PLAN["online"].values()})


def table(name):
    return pd.read_csv(ROOT/(name+".csv"))


def envelope(groups):
    # Post-hoc tighter bound. For each month/seed/channel allow either the old
    # monthly class or a locked source with freely varying low group amplitudes.
    m=table("ceiling_channels").query("pool=='soft'").set_index(KEY)
    high=table("relaxed_channels").set_index(KEY)
    g=groups[groups.arm.isin(SOURCES)].groupby(KEY+["arm"])[["oracle","high_gain"]].sum()
    free=g.sum(axis=1).unstack()
    if free.isna().any().any() or set(free)!=set(SOURCES) or not free.index.equals(m.sort_index().index):
        raise ValueError("Missing source oracle")
    u=m[["n","base","lower","upper"]].join(free).join(high[["relaxed"]])
    best=u[SOURCES].max(axis=1)
    u["union_lower"]=np.maximum(u.lower,best)
    u["union_upper"]=np.maximum(u.upper,best)
    if (u.union_lower>u.relaxed+1e-10).any() or u.isna().any().any():
        raise ValueError("Invalid envelope")
    return u.reset_index()


def aggregate(bounds,keys):
    parts=[]
    for scope,g in [("all",bounds),("no_rain",bounds[bounds.channel!="rain (mm)"])]:
        cols=["base","lower","upper","union_lower","union_upper","relaxed"]+SOURCES
        part=g.copy()
        part["scope"]=scope
        part[cols]=part[cols].mul(part.n,axis=0)
        t=part.groupby(["scope"]+keys)[cols+["n"]].sum()
        parts.append(t[cols].div(t.n,axis=0).reset_index())
    return pd.concat(parts,ignore_index=True)


def ratios(scores,bounds,keys):
    keys=["scope"]+keys
    z=scores.merge(bounds,on=keys,validate="many_to_one")
    if len(z)!=len(scores):
        raise ValueError("Missing denominator")
    np.testing.assert_allclose(z.base-z.mse,z.base_mse_gain,atol=1e-11)
    if (z.base_mse_gain>z.union_upper+1e-10).any():
        raise ValueError("Invalid union upper bound")
    def add(label,gain):
        for name,lo,hi in [("monthly",z.lower,z.upper),("union",z.union_lower,z.union_upper),
                           ("relaxed",z.relaxed,z.relaxed)]:
            x,y=100*gain/lo,100*gain/hi
            z[name+"_"+label+"_min"]=np.minimum(x,y)
            z[name+"_"+label+"_max"]=np.maximum(x,y)
    add("pct",z.base_mse_gain)
    for ref in ["cal","cal_ridge","ridge_constant"]:
        a=z.mse.where(z.arm==ref).groupby([z[k] for k in keys]).transform("max")
        add("vs_"+ref+"_pp",a-z.mse)
    for name,source in {**{a:s for a,(s,_) in PLAN["online"].items()},**{s:s for s in SOURCES}}.items():
        ix=z.arm==name
        z.loc[ix,"same_source_oracle_gain"]=z.loc[ix,source]
        z.loc[ix,"same_source_pct"]=100*z.loc[ix,"base_mse_gain"]/z.loc[ix,source].where(z.loc[ix,source]>0)
    return z


def diagnostics(groups,annual):
    g=groups.copy()
    g["family"]=np.select([g.expert.str.startswith("ridge"),g.expert.isin(["mlp","tcn"])],
                          ["ridge","neural"],default="off")
    g["change"]=g.gain-g.old_gain
    cols=["gain","old_gain","change","too_large","too_small","up_gain","down_gain","oracle"]
    n=annual.n_origins.iloc[0]
    factor=g.n/(n*len(PLAN["seeds"])*21)
    g[cols+["high_gain"]]=g[cols+["high_gain"]].mul(factor,axis=0)
    np.testing.assert_allclose(g.change,g.up_gain+g.down_gain,atol=1e-12)
    def sums(keys):
        return g.groupby(["arm"]+keys)[cols].sum().reset_index()
    a=sums([]).set_index("arm")
    a["high_gain"]=g.groupby("arm").high_gain.sum()
    b=annual.set_index("arm").loc[a.index]
    np.testing.assert_allclose(a.gain+a.high_gain,b.base_mse_gain,atol=1e-10)
    np.testing.assert_allclose(a.oracle+a.high_gain,b.same_source_oracle_gain,atol=1e-10)
    np.testing.assert_allclose(a.oracle-a.gain,a.too_large+a.too_small,atol=1e-10)
    return dict(regret=a.reset_index(),family=sums(["family"]),expert=sums(["expert"]),
                channel=sums(["channel"]),month_family=sums(["fold","family"]))


def main():
    verify(ROOT/"summary_lock.json")
    verify(ROOT/"evaluation.json")
    for path,digest in read(ROOT/"ceiling_check.json")["files"].items():
        if sha(ROOT/path)!=digest:
            raise ValueError("Changed certificate "+path)
    groups=pd.concat([pd.read_csv(ROOT/m/"groups.csv.gz") for m in PLAN["months"]],ignore_index=True)
    bounds=envelope(groups)
    tables={"bounds_channels":bounds}
    for name,keys in [("summary",[]),("by_seed",["seed"]),("by_fold",["fold"]),("by_fold_seed",["fold","seed"])]:
        tables["capture_"+name]=ratios(table(name),aggregate(bounds,keys),keys)
    tables.update(diagnostics(groups,tables["capture_summary"].query("scope=='all'")))
    costs=[]
    for f in PLAN["months"]:
        for seed in PLAN["seeds"]:
            folder=ROOT/f/str(seed)
            fit=read(folder/"fit.json")["stats"]
            selection=read(folder/"selection.json")
            costs.append(dict(fold=f,seed=seed,fit_seconds=fit["seconds"],selection_seconds=selection["seconds"],
                              support=sum(selection["support"][:4])))
    tables["cost"]=pd.DataFrame(costs)
    files={}
    for name,frame in tables.items():
        p=ROOT/(name+".csv")
        frame.to_csv(p,index=False)
        files[p.as_posix()]=sha(p)
    write(ROOT/"capture_lock.json",dict(summary=sha(ROOT/"summary_lock.json"),
          certificate=sha(ROOT/"ceiling_check.json"),source=sha(__file__),files=files))


if __name__=="__main__":
    main()
