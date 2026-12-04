"""After scoring only: split the remaining hindsight gap without changing any action."""
import numpy as np
import pandas as pd

from gain_data import ROOT,PLAN
from gain_runtime import read_plans
from oci_study import read
from train_gain import verify


def decompose(plan,low,high):
    q=np.asarray(plan["q"])
    values=np.concatenate(((q.T@low@q).diagonal(axis1=1,axis2=2),high),axis=1)
    actual=gate=match=0.
    for g in plan["groups"]:
        score=values[:,g["cols"]].sum(1)
        selected=score[g["action"]]
        actual+=selected*int(g["enabled"])
        gate+=max(0.,selected)
        match+=score.max()
    return actual,gate,match


def main():
    verify(ROOT/"evaluation.json")
    bounds=pd.read_csv(ROOT/"ceiling_channels.csv").query("pool=='full'").set_index(["fold","seed","channel"])
    rows=[]
    costs=[]
    for fold in PLAN["months"]:
        for seed in PLAN["seeds"]:
            folder=ROOT/fold/str(seed)
            model=read_plans(folder)
            stats=read(folder/"fit.json")["stats"]
            sel=read(folder/"selection.json")
            costs.append(dict(fold=fold,seed=seed,fit_seconds=stats["seconds"],ridge_seconds=stats["ridge_seconds"],
                              calibration_seconds=sel["seconds"],**sel["support"]))
            with np.load(ROOT/fold/f"evaluation_{seed}.npz") as data:
                for c,channel in enumerate(model["channels"]):
                    b=bounds.loc[(fold,seed,channel)]
                    actual,gate,match=decompose(model["plans"]["dynamic"][c],data["low"][c],data["high"][c])
                    if not actual<=gate+1e-12 or not gate<=match+1e-12 or not match<=b.upper+1e-9:
                        raise ArithmeticError("Inconsistent nested decision classes")
                    rows.append(dict(fold=fold,seed=seed,channel=channel,n=int(data["n"]),actual=actual,
                                     gate_oracle=gate,match_oracle=match,bound=b.upper,
                                     gate_gap=gate-actual,match_gap=match-gate,
                                     grouping_gap_upper=b.upper-match,
                                     grouping_gap_lower=max(0.,b.lower-match)))
    df=pd.DataFrame(rows)
    df.to_csv(ROOT/"gap_targets.csv",index=False)
    costs=pd.DataFrame(costs)
    costs.to_csv(ROOT/"costs.csv",index=False)
    grouped=[]
    for scope,v in [("all",df),("no_rain",df[df.channel!="rain (mm)"])]:
        for fold,part in [("all",v),*v.groupby("fold")]:
            grouped.append(dict(scope=scope,fold=fold,**{k:np.average(part[k],weights=part.n)
                                for k in df.columns[4:]}))
    out=pd.DataFrame(grouped)
    check=out.query("scope=='all' and fold=='all'").iloc[0]
    expected=pd.read_csv(ROOT/"summary.csv").set_index("arm").loc["dynamic","base_mse_gain"]
    np.testing.assert_allclose(check.actual,expected,atol=1e-9)
    out.to_csv(ROOT/"gap.csv",index=False)
    print(out.query("fold=='all'").to_string(index=False))


if __name__=="__main__":
    main()
