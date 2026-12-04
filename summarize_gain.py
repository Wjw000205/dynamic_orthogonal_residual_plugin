"""Summarize paired monthly forecasts and gains attainable with the same expert pool."""
import numpy as np
import pandas as pd

from gain_data import PLAN,ROOT
from native import sha,write
from oci_study import read
from summarize_adaptive import paired_intervals,seed_effects
from train_gain import verify

LOSSES=["mse","mae","no_rain_mse","no_rain_mae"]
KEYS=["fold","seed","origin","arm"]
COMPARE=[("dynamic",r) for r in ["base","legacy_fixed4","legacy_tcn","legacy_semantic","fixed",
         "fixed_low_fine_high","diagonal","single","no_gate","no_penalty","low_only","ridge_only"]]+[
         ("fixed","base"),("legacy_fixed4","base"),("legacy_tcn","base"),("low_only","fixed_low"),
         ("low_no_gate","fixed_low_no_gate"),("ridge_low","legacy_fixed4"),("ridge_low","legacy_rotation"),
         ("no_gate","fixed_no_gate"),("mean_no_gate","single_no_gate"),("no_gate","mean_no_gate"),
         ("no_gate","base"),("high_only","base"),("fixed_low_fine_high","fixed")]


def load():
    result=verify(ROOT/"evaluation.json")
    prev=read(ROOT/"tcn"/"evaluation.json")
    assert result["policy_lock"]==prev["main_sha"]==sha(ROOT/"policy_lock.json")
    assert sha(ROOT/"tcn"/"origins.csv.gz")==prev["files"]["origins.csv.gz"]
    df=pd.concat([pd.read_csv(p/"origins.csv.gz") for p in (ROOT,ROOT/"tcn")],ignore_index=True)
    if df[KEYS].isna().any().any() or df.duplicated(KEYS).any() or not np.isfinite(df[LOSSES]).all().all():
        raise ValueError("Incomplete panel")
    if set(df.seed)!=set(PLAN["seeds"]):
        raise ValueError("Missing seed")
    count=df.arm.nunique()*len(PLAN["seeds"])
    for f in PLAN["months"]:
        sizes=df.loc[df.fold==f].groupby("origin").size()
        if list(sizes.index)!=read(ROOT/f/"windows.json")["evaluation"] or not (sizes==count).all():
            raise ValueError(f"Unpaired origins in {f}")
    return df


def agg(df,keys):
    g=df.groupby(keys+["arm"])
    out=g[LOSSES].mean().join(g.origin.nunique().rename("n_origins")).reset_index()
    for ref in ("base","legacy_fixed4"):
        for name in LOSSES:
            a=out[name].where(out.arm==ref)
            out[ref+"_"+name+"_gain"]=(a.groupby([out[k] for k in keys]).transform("max") if keys else a.max())-out[name]
    return out


def intervals(df):
    results=[]
    for scope,prefix in [("all",""),("no_rain","no_rain_")]:
        frame=df[KEYS+[prefix+"mse",prefix+"mae"]].rename(columns={prefix+m:m for m in ["mse","mae"]})
        pairs=[(a,b,m) for a,b in COMPARE for m in ("mse","mae")]
        def means(keys):
            g=frame.groupby(keys+["arm"])
            return g[["mse","mae"]].mean().join(g.origin.nunique().rename("n_origins")).reset_index()
        effect=seed_effects(means(["fold","seed"]),means(["seed"]),pairs)
        paired,runs=paired_intervals(frame,pairs,effect)
        results.append(paired.drop(columns="primary").assign(scope=scope))
        effect.to_csv(ROOT/("deltas_"+scope+".csv"),index=False)
    runs.to_csv(ROOT/"runs.csv",index=False)
    pd.concat(results).to_csv(ROOT/"paired.csv",index=False)


def groups(summary):
    d=pd.read_csv(ROOT/"groups.csv.gz")
    d["active_rank"]=d["rank"]*d.enabled
    d["harm"]=d.executed_gain.clip(upper=0)
    d["benefit"]=d.executed_gain.clip(lower=0)
    d["missed"]=d.raw_gain.clip(lower=0)*(~d.enabled)
    d["avoided"]=-d.raw_gain.clip(upper=0)*(~d.enabled)
    keys=["fold","seed","channel","arm"]
    sizes=d.groupby(keys).agg(
        n=("n","first"),K=("slot","size"),active_K=("enabled","sum"),active_rank=("active_rank","sum"),
        rank=("rank","sum"),gain=("executed_gain","sum"))
    sizes["types"]=d[d.enabled].groupby(keys).expert.nunique().reindex(sizes.index,fill_value=0)
    if not (sizes["rank"]==96).all():
        raise ValueError("Missing dimensions")
    sizes=sizes.reset_index()
    sizes.to_csv(ROOT/"group_counts.csv",index=False)
    totals=[]
    for arm,part in sizes.groupby("arm"):
        avg=lambda v:np.average(v,weights=part.n)
        totals.append(dict(arm=arm,K=avg(part.K),active_K=avg(part.active_K),active_rank=avg(part.active_rank),
                    all_off=avg(part.active_K==0),multiple_experts=avg(part.types>1),gain=avg(part.gain)))
    totals=pd.DataFrame(totals).set_index("arm")
    np.testing.assert_allclose(totals.gain,summary.set_index("arm").loc[totals.index,"base_mse_gain"],atol=1e-9)
    totals.to_csv(ROOT/"group_summary.csv")
    dynamic=d[d.arm=="dynamic"].copy()
    denominator=sizes[sizes.arm=="dynamic"].n.sum()
    cols=["executed_gain","raw_gain","harm","benefit","missed","avoided","active_rank"]
    dynamic[cols]=dynamic[cols].mul(dynamic.n/denominator,axis=0)
    for label,by in [("bands",["band"]),("experts",["expert"]),("targets",["channel"]),("band_experts",["band","expert"])]:
        dynamic.groupby(by)[cols].sum().to_csv(ROOT/("dynamic_"+label+".csv"))


def capture():
    rows=[]
    for detail,score_file,bound_file in [([],"summary","summary"),(["seed"],"by_seed","by_seed"),
                                        (["fold","seed"],"by_fold_seed","monthly")]:
        scores=pd.read_csv(ROOT/(score_file+".csv"))
        bounds=pd.read_csv(ROOT/("ceiling_"+bound_file+".csv"))
        for b in bounds.itertuples():
            if b.pool not in ("full","low","ridge_low"):
                continue
            matched=scores
            for k in detail:
                matched=matched[matched[k]==getattr(b,k)]
            loss=matched.set_index("arm")["mse" if b.scope=="all" else "no_rain_mse"]
            np.testing.assert_allclose(loss.base,b.base,atol=1e-9)
            arms={"full":["dynamic","fixed","diagonal","single","no_gate","fixed_low_fine_high","fixed_no_gate","mean_no_gate"],
                  "low":["low_only","fixed_low","low_no_gate","fixed_low_no_gate"],
                  "ridge_low":["ridge_low","legacy_fixed4","legacy_rotation","legacy_semantic","legacy_joint"]}[b.pool]
            ref={"full":"fixed","low":"fixed_low","ridge_low":"legacy_fixed4"}[b.pool]
            for arm in arms:
                gain=b.base-loss[arm]
                if gain>b.upper+1e-8:
                    raise ValueError(f"Feasible policy exceeds certificate {arm}")
                def ratio(num,offset):
                    if b.lower-offset<=1e-12:
                        return np.nan,np.nan
                    return sorted((num/(b.lower-offset),num/(b.upper-offset)))
                lo,hi=ratio(gain,0)
                inc_lo,inc_hi=ratio(loss[ref]-loss[arm],b.base-loss[ref])
                rows.append(dict(fold=getattr(b,"fold","all"),seed=getattr(b,"seed","all"),
                    scope=b.scope,pool=b.pool,arm=arm,n=b.n,base=b.base,mse=loss[arm],gain=gain,
                    possible_gain_min=b.lower,possible_gain_max=b.upper,realized_min=lo,realized_max=hi,
                    fixed_reference=ref,over_fixed=loss[ref]-loss[arm],remaining_closed_min=inc_lo,
                    remaining_closed_max=inc_hi,oracle_fixed=b.fixed,oracle_diagonal=b.diagonal))
    pd.DataFrame(rows).to_csv(ROOT/"capture.csv",index=False)


def main():
    df=load()
    summary=agg(df,[])
    for label,keys in [("summary",[]),("by_fold",["fold"]),("by_seed",["seed"]),("by_fold_seed",["fold","seed"])]:
        agg(df,keys).to_csv(ROOT/(label+".csv"),index=False)
    intervals(df)
    groups(summary)
    capture()
    write(ROOT/"summary_receipt.json",dict(code=sha(__file__),files={p.name:sha(p) for p in sorted(ROOT.glob("*.csv"))}))
    print(summary[["arm","mse","mae","base_mse_gain","legacy_fixed4_mse_gain"]].to_string(index=False))


if __name__=="__main__":
    main()
