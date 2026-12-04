"""Decompose monthly negative transfers and strength regret using already scored forecasts."""
import numpy as np
import pandas as pd

from soft_data import ROOT,PLAN
from summarize_soft import load
from train_gain import verify


def main():
    verify(ROOT/"evaluation.json")
    g=load("groups")
    g=g[g.arm.isin(["dynamic","soft","soft_fixed","soft_ridge"])].copy()
    g["scale_gap"]=g.scale_gain-g.executed_gain
    g["class_gap"]=g.match_gain-g.scale_gain
    g["negative"]=g.executed_gain.clip(upper=0)
    g["strength_error"]=np.select([
        (g.oracle_scale==0)&(g.alpha>0),g.alpha>g.oracle_scale+1e-10,
        g.alpha<g.oracle_scale-1e-10],["should_close","too_large","too_small"],default="optimal")
    fields=["executed_gain","negative","scale_gap","class_gap","prediction_energy"]
    rows=[]
    for (arm,fold),v in g.groupby(["arm","fold"]):
        n=int(v.n.iloc[0])
        denom=len(PLAN["seeds"])*v.channel.nunique()
        for axis in ["channel","expert","band","strength_error"]:
            for key,part in v.groupby(axis):
                rows.append(dict(arm=arm,fold=fold,n=n,axis=axis,key=key,groups=len(part),
                                 **(part[fields].sum()/denom).to_dict()))
    df=pd.DataFrame(rows)
    df.to_csv(ROOT/"monthly_attribution.csv",index=False)
    df[fields]=df[fields].mul(df.n/df.drop_duplicates("fold").n.sum(),axis=0)
    totals=df.groupby(["arm","axis","key"],as_index=False)[fields].sum()
    totals.to_csv(ROOT/"attribution.csv",index=False)
    for arm in df.arm.unique():
        v=totals[totals.arm==arm].groupby("axis").executed_gain.sum()
        ref=pd.read_csv(ROOT/"summary.csv").set_index("arm").loc[arm,"base_mse_gain"]
        np.testing.assert_allclose(v,ref,atol=1e-9)
    print(totals.query("arm=='soft' and axis=='strength_error'").to_string(index=False))


if __name__=="__main__":
    main()
