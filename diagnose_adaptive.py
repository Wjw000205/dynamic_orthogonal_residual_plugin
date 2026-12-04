"""Descriptive breakdown after scoring. No policy selection or weight changes."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("reports_adaptive")


def read(p):
    return json.loads(p.read_text(encoding="utf8"))


def main():
    cfg = read(ROOT/"protocol.json")
    costs = []
    for folder in sorted(ROOT.glob("2021-*/20??")):
        for name in cfg["candidates"]+["flat_mlp"]:
            r = read(folder/(name+".json"))
            costs.append(dict(fold=folder.parent.name,seed=int(folder.name),expert=name,
                              **{k:r[k] for k in ("epoch","steps","seconds","trainable")},
                              improving_at_cap=r["curve"][-1]["select"]<r["curve"][-2]["select"]))
    costs = pd.DataFrame(costs)
    costs.to_csv(ROOT/"costs.csv",index=False)
    d = pd.read_csv(ROOT/"state_decisions.csv")
    d = d[d.n>0].copy()
    keys = ["fold","seed","state"]
    stats = pd.read_csv(ROOT/"origins.csv.gz",usecols=keys+["arm","mse","mae"])
    means = stats.groupby(keys+["arm"])[["mse","mae"]].mean().reset_index()
    d = d.merge(means,on=keys+["arm"],validate="one_to_one")
    raw = d[d.arm=="adaptive_match_gate"].set_index(keys).copy()
    raw["gate_case"] = np.select([raw.active_K==0,raw.active_K==raw.K],["off","on"],default="partial")
    raw["partition_change"] = np.select([raw.K==1,raw.K==3,raw.partition=="atomic"],
                                         ["merged","split_three","same_K_other_bank"],default="unchanged")
    for model,ref in [("adaptive_match","owner_match"),("adaptive_match","adaptive_same"),
                      ("adaptive_match_gate","adaptive_match"),("adaptive_match_gate","adaptive_match_state_gate")]:
        def loss(arm):
            return d[d.arm==arm].set_index(keys).mse
        raw[model+"_over_"+ref] = loss(ref)-loss(model)
    raw["loaded_heads_params"] = 0
    # Runtime loads whole selected banks over all routes, even routes absent in evaluation.
    for (fold,seed),row in costs.groupby(["fold","seed"]):
        plan = read(ROOT/fold/str(seed)/"plans.json")["policies"]["adaptive_match_gate"]
        used = {c["expert"] for e in plan["states"].values() for c in e["groups"].values() if c["enabled"]}
        raw.loc[(fold,seed),"loaded_heads_params"] = row[row.expert.isin(used)].trainable.sum()
    raw.to_csv(ROOT/"attribution.csv")
    cols = [c for c in raw if "_over_" in c]
    rows = []
    for axis in ("K","partition_change","gate_case","mixed","state"):
        for level,v in raw.groupby(axis):
            rows.append(dict(axis=axis,level=level,n_seed_origins=v.n.sum(),fraction=v.n.sum()/raw.n.sum(),
                             **{c:(v.n*v[c]).sum()/raw.n.sum() for c in cols}))
    pd.DataFrame(rows).to_csv(ROOT/"contributions.csv",index=False)
    # Check the group-level sum against direct output errors, averaged over the full panel.
    groups = pd.read_csv(ROOT/"group_gains.csv").query("n>0")
    losses = stats.groupby("arm").mse.mean()
    for col,arm in [("raw_future_gain","adaptive_match"),("executed_gain","adaptive_match_gate")]:
        np.testing.assert_allclose((groups.n*groups[col]).sum()/raw.n.sum(),losses.base-losses[arm],atol=2e-6)
    print(costs.groupby("expert").agg(params=("trainable","first"),seconds=("seconds","sum"),
          epoch_zero=("epoch",lambda x:(x==0).sum()),at_cap=("epoch",lambda x:(x==6).sum())))
    print(pd.DataFrame(rows).to_string(index=False))


if __name__=="__main__":
    main()
