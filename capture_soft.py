"""Compare gains against matched hindsight decision classes on the same origins."""
import numpy as np
import pandas as pd

from native import sha,write
from soft_data import ROOT

ARMS=["base","dynamic","fixed","no_gate","fixed_no_gate","legacy_fixed4","soft","soft_fixed",
      "soft_local","scale_only","scale_prior","binary_match","same_match_binary","soft_ridge","soft_low"]
HARD={"base","dynamic","fixed","no_gate","fixed_no_gate","legacy_fixed4","binary_match","same_match_binary"}


def ratio(g,lo,hi):
    if lo<=1e-12:
        return np.nan,np.nan
    return sorted([g/lo,g/hi])


def main():
    rows=[]
    for level,filename in [([],"summary"),(["seed"],"by_seed"),(["fold","seed"],"by_fold_seed")]:
        df=pd.read_csv(ROOT/(filename+".csv"))
        bounds=pd.read_csv(ROOT/("ceiling_"+("monthly" if len(level)==2 else filename)+".csv"))
        for b in bounds.itertuples():
            sample=df
            for key in level:
                sample=sample[sample[key]==getattr(b,key)]
            loss=sample.set_index("arm")["mse" if b.scope=="all" else "no_rain_mse"]
            np.testing.assert_allclose(loss.base,b.base,atol=1e-10)
            for arm in ARMS:
                gain=b.base-loss[arm]
                valid=b.pool=="soft" or arm in HARD
                if valid and gain>b.upper+1e-8:
                    raise ValueError("Policy exceeded its matched bound")
                lo,hi=ratio(gain,b.lower,b.upper)
                inc_lo,inc_hi=ratio(loss.dynamic-loss[arm],b.lower-b.base+loss.dynamic,b.upper-b.base+loss.dynamic)
                diff_lo,diff_hi=ratio(loss.dynamic-loss[arm],b.lower,b.upper)
                rows.append(dict(fold=getattr(b,"fold","all"),seed=getattr(b,"seed","all"),arm=arm,
                    scope=b.scope,pool=b.pool,within_class=valid,n=b.n,base=b.base,mse=loss[arm],gain=gain,
                    possible_min=b.lower,possible_max=b.upper,ratio_min=lo,ratio_max=hi,
                    change_min=diff_lo,change_max=diff_hi,old_gap_closed_min=inc_lo,old_gap_closed_max=inc_hi))
    pd.DataFrame(rows).to_csv(ROOT/"capture.csv",index=False)
    keys=["fold","seed","channel"]
    target=pd.read_csv(ROOT/"target_decisions.csv")
    ceiling=pd.read_csv(ROOT/"ceiling_channels.csv")
    merged=target[target.arm.isin(ARMS[1:])].merge(ceiling[ceiling.pool=="soft"][keys+["lower","upper"]],
                                                  on=keys,validate="many_to_one")
    if len(merged)!=len(ceiling[ceiling.pool=="soft"])*(len(ARMS)-1):
        raise ValueError("Incomplete certificate coverage")
    if ((merged.executed_gain>merged.scale_gain+1e-9)|(merged.scale_gain>merged.match_gain+1e-9)|
            (merged.match_gain>merged.upper+1e-9)).any():
        raise ValueError("Invalid nested gains")
    merged["scale_gap"]=merged.scale_gain-merged.executed_gain
    merged["match_gap"]=merged.match_gain-merged.scale_gain
    merged["geometry_min"]=(merged.lower-merged.match_gain).clip(lower=0)
    merged["geometry_max"]=merged.upper-merged.match_gain
    details=[]
    for arm,v in merged.groupby("arm"):
        for scope,w in [("all",v),("no_rain",v[v.channel!="rain (mm)"])]:
            for f,b in [("all",w),*w.groupby("fold")]:
                details.append(dict(arm=arm,scope=scope,fold=f,**{k:np.average(b[k],weights=b.n)
                    for k in ["executed_gain","scale_gain","match_gain","lower","upper","scale_gap",
                              "match_gap","geometry_min","geometry_max"]}))
    gap=pd.DataFrame(details)
    gap.to_csv(ROOT/"gap.csv",index=False)
    # Dynamic and soft share the same physical groups, hence the same rematching oracle.
    a,b=[gap[gap.arm==k].set_index(["scope","fold"]).match_gain.sort_index() for k in ("dynamic","soft")]
    np.testing.assert_allclose(a,b,rtol=0,atol=1e-10)
    write(ROOT/"capture_check.json",dict(code=sha(__file__),source=sha(ROOT/"ceiling_check.json"),
          files={p:sha(ROOT/p) for p in ("capture.csv","gap.csv","target_decisions.csv","summary.csv")}))
    print(gap.query("scope=='all' and fold=='all'").to_string(index=False))


if __name__=="__main__":
    main()
