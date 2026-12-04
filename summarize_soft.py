"""Aggregate locked predictions by genuine origin, report paired intervals and decision attribution."""
import numpy as np
import pandas as pd

from native import sha,write
from oci_study import read
from soft_data import ROOT,PLAN
from summarize_adaptive import paired_intervals,seed_effects
from train_gain import verify

METRICS=["mse","mae","no_rain_mse","no_rain_mae"]
KEY=["fold","seed","origin","arm"]
STRESS=["drop_last_","only_first_","empty_"]
PAIRS=[("soft",r) for r in ["base","dynamic","fixed","fixed_no_gate","no_gate","soft_fixed",
                           "scale_only","scale_prior","soft_local","same_match_binary","binary_match",
                           "soft_low","soft_ridge","legacy_fixed4","ridge_only"]]+[
    ("scale_only","dynamic"),("scale_prior","scale_only"),("soft_fixed","fixed"),("soft_fixed","fixed_no_gate"),
    ("dynamic","base"),("fixed_no_gate","base"),("soft_local","scale_only"),
    ("binary_match","dynamic"),("soft_fixed","base")]
for prefix in STRESS:
    PAIRS.extend([(prefix+"soft",prefix+r) for r in ("dynamic","soft_local")])
    PAIRS.append((prefix+"soft","base"))


def load(kind):
    return pd.concat([pd.read_csv(ROOT/f/(kind+".csv.gz")) for f in PLAN["months"]
                      if read(ROOT/f/"windows.json")["evaluation"]],ignore_index=True)


def paired(df):
    tables,delta=[],[]
    for label,prefix in [("all",""),("no_rain","no_rain_")]:
        sample=df[KEY+[prefix+"mse",prefix+"mae"]].rename(columns={prefix+k:k for k in ["mse","mae"]})
        def agg(keys):
            return sample.groupby(keys+["arm"],as_index=False).agg(
                n_origins=("origin","nunique"),mse=("mse","mean"),mae=("mae","mean"))
        contrasts=[(a,b,k) for a,b in PAIRS for k in ("mse","mae")]
        effects=seed_effects(agg(["fold","seed"]),agg(["seed"]),contrasts)
        intervals,runs=paired_intervals(sample,contrasts,effects)
        tables.append(intervals.drop(columns="primary").assign(scope=label))
        delta.append(effects.assign(scope=label))
    runs.to_csv(ROOT/"runs.csv",index=False)
    pd.concat(tables).to_csv(ROOT/"paired.csv",index=False)
    pd.concat(delta).to_csv(ROOT/"deltas.csv",index=False)


def aggregate(df,keys):
    g=df.groupby(keys+["arm"])
    out=g[METRICS].mean().join(g.origin.nunique().rename("n_origins")).reset_index()
    for ref in ("base","dynamic","fixed_no_gate"):
        for metric in METRICS[:2]:
            r=out[metric].where(out.arm==ref)
            out[ref+"_"+metric+"_gain"]=(r.groupby([out[k] for k in keys]).transform("max") if keys else r.max())-out[metric]
    return out


def decisions(summary):
    g=load("groups")
    g["on"]=g.alpha>0
    g["fractional"]=(g.alpha>0)&(g.alpha<1)
    g["rematched"]=g.original!=g.expert
    g["positive"]=g.executed_gain.clip(lower=0)
    g["negative"]=g.executed_gain.clip(upper=0)
    g["active_rank"]=g["rank"]*g.on
    g["scaled_rank"]=g["rank"]*g.alpha**2
    keys=["fold","seed","arm","channel"]
    val=["active_rank","scaled_rank","executed_gain","scale_gain","match_gain","negative","positive"]
    totals=g.groupby(keys)[val+["rank","on","fractional","rematched"]].sum()
    totals["n"]=g.groupby(keys).n.first()
    totals["K"]=g.groupby(keys).size()
    assert (totals["rank"]==96).all()
    totals=totals.reset_index()
    totals.to_csv(ROOT/"target_decisions.csv",index=False)
    rows=[]
    for arm,v in totals.groupby("arm"):
        avg=lambda x:float(np.average(x,weights=v.n))
        record={k:avg(v[k]) for k in val+["K","on"]}
        record.update(arm=arm,all_off=avg(v.on==0),fractional_share=avg(v.fractional)/avg(v.K),
                      rematched_share=avg(v.rematched)/avg(v.K))
        np.testing.assert_allclose(record["executed_gain"],summary.loc[arm,"base_mse_gain"],atol=1e-9)
        rows.append(record)
    pd.DataFrame(rows).to_csv(ROOT/"decisions.csv",index=False)
    for axis in ("band","expert","channel"):
        part=g[g.arm.isin(["soft","dynamic","scale_only","scale_prior","soft_fixed","fixed_no_gate"])].copy()
        weights=part.n/totals.loc[totals.arm=="soft","n"].sum()
        part[val]=part[val].mul(weights,axis=0)
        part.groupby(["arm",axis])[val].sum().to_csv(ROOT/("by_"+axis+".csv"))
    # Same geometric groups, compare how gains change when a hard-zero group is revived.
    subset=g[g.arm.isin(["soft","dynamic"])].copy()
    index=["fold","seed","channel","slot"]
    a,b=[subset[subset.arm==k].set_index(index).sort_index() for k in ("dynamic","soft")]
    assert a.index.equals(b.index) and (a["rank"]==b["rank"]).all()
    change=pd.DataFrame(dict(old_on=a.on,new_on=b.on,new_fractional=b.fractional,
                      changed_expert=a.expert!=b.expert,n=b.n,old=a.executed_gain*b.n,new=b.executed_gain*b.n))
    denom=totals.loc[totals.arm=="soft","n"].sum()
    change=change.groupby(["old_on","new_on","new_fractional","changed_expert"]).sum()
    change[["old","new"]]/=denom
    change["increment"]=change.new-change.old
    change.to_csv(ROOT/"switches.csv")


def main():
    verify(ROOT/"evaluation.json")
    df=load("origins")
    if df.duplicated(KEY).any() or not np.isfinite(df[METRICS]).all().all() or set(df.seed)!=set(PLAN["seeds"]):
        raise ValueError("Invalid paired panel")
    for f in PLAN["months"]:
        counts=df[df.fold==f].groupby("origin").size()
        if counts.index.tolist()!=read(ROOT/f/"windows.json")["evaluation"] or not (counts==df.arm.nunique()*3).all():
            raise ValueError(f"Mismatched panel {f}")
    for keys,label in [([],"summary"),(["seed"],"by_seed"),(["fold"],"by_fold"),(["fold","seed"],"by_fold_seed")]:
        aggregate(df,keys).to_csv(ROOT/(label+".csv"),index=False)
    summary=aggregate(df,[]).set_index("arm")
    print(summary[METRICS].to_string(),flush=True)
    decisions(summary)
    paired(df)
    rows=[]
    for f in PLAN["months"]:
        for seed in PLAN["seeds"]:
            folder=ROOT/f/str(seed)
            train,sel=read(folder/"fit.json")["stats"],read(folder/"selection.json")
            rows.append(dict(fold=f,seed=seed,train_seconds=train["seconds"],selection_seconds=sel["seconds"],
                             **sel["windows"],**{"blocks"+str(i):v for i,v in enumerate(sel["support"][:4])},
                             prior=sel["prior_weight"]))
    pd.DataFrame(rows).to_csv(ROOT/"costs.csv",index=False)
    write(ROOT/"summary_check.json",dict(code=sha(__file__),evaluation=sha(ROOT/"evaluation.json"),
        files={p.name:sha(p) for p in ROOT.glob("*.csv") if not p.name.startswith(("ceiling","capture","gap"))}))


if __name__=="__main__":
    main()
