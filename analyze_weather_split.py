"""Describe why measured monthly corrections help or hurt, relative to their common anchor."""
from pathlib import Path
import json
import pandas as pd
from weather_split_stats import paired_intervals

ROOT=Path("reports_weather_split")


def main():
    out=[]
    for policy in ("selected","last"):
        rows=pd.read_csv(ROOT/policy/"by_seed_fold.csv")
        for obs in rows.itertuples():
            r=json.loads((ROOT/obs.fold/str(obs.seed)/obs.arm/"training.json").read_text())
            epoch=r["epoch"] if policy=="selected" else 6
            select_gain=r["trace"][0]["select"]-r["trace"][epoch]["select"]
            if obs.energy==0:
                interpretation="zero increment"
            elif obs.inner<=0:
                interpretation="nonpositive alignment"
            elif 2*obs.inner<=obs.energy:
                interpretation="positive alignment, excessive update energy"
            else:
                interpretation="positive gain"
            out.append(dict(fold=obs.fold,seed=obs.seed,arm=obs.arm,policy=policy,epoch=epoch,
                        select_gain=select_gain,next_month_gain=obs.anchor_mse_gain,inner=obs.inner,energy=obs.energy,
                        interpretation=interpretation,base_gain=obs.base_mse_gain,mlp_gain=obs.mlp_mse_gain))
    frame=pd.DataFrame(out)
    frame.to_csv(ROOT/"direction_transfer.csv",index=False)
    print(frame.groupby(["policy","arm","interpretation"]).size().to_string())
    raw=pd.read_csv(ROOT/"evaluation_origins.csv.gz",parse_dates=["timestamp"])
    comparisons=[]
    for policy,group in raw[raw.arm.isin(("tangent","radial"))].groupby("policy"):
        table,_=paired_intervals(group,96,"tangent",2000,"timestamp","10min")
        comparisons.append(table[(table.arm=="radial")&(table.reference=="tangent")].assign(policy=policy))
    pd.concat(comparisons,ignore_index=True).to_csv(ROOT/"radial_vs_tangent.csv",index=False)


if __name__=="__main__":
    main()
