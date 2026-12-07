"""Verify input bindings, directions of comparisons, and the retrospective gain ladder."""
import numpy as np
import pandas as pd

from audit_blend_geometry import OUT
from blend_data import ROOT,TASKS
from native import sha
from oci_study import read
from train_gain import verify


def check(path,digest):
    if sha(path)!=digest:
        raise ValueError("Changed "+str(path))


def main():
    cases=read(OUT/"cases_lock.json")
    check("audit_blend_cases.py",cases["source"])
    for p,d in cases["inputs"].items():
        check(p,d)
    for p,d in cases["files"].items():
        check(OUT/p,d)
    for name,source in [("alignment","alignment"),("risk","geometry"),("veto","recent")]:
        check("audit_blend_"+source+".py",verify(OUT/(name+"_lock.json"))["source"])
    check("audit_blend_partitions.py",verify(OUT/"partitions/summary_lock.json")["source"])
    risk=pd.read_csv(OUT/"risk_ladder.csv")
    if (np.diff(risk[["actual","beta","strength","rematch","split"]],axis=1)<-1e-9).any():
        raise ArithmeticError("Non-nested gain ladder")
    if (np.diff(risk[["static_current","static_same_K","static_single"]],axis=1)<-1e-9).any():
        raise ArithmeticError("Inconsistent same-K optimum")
    actual=pd.read_csv(ROOT/"summary.csv").query("arm=='blend'").set_index("task")
    for task in TASKS:
        check("audit_blend_geometry.py",verify(OUT/(task+"_audit.json"))["source"])
        row=risk[(risk.task==task)&(risk.level=="task")].iloc[0]
        np.testing.assert_allclose(row.actual,actual.loc[task,"mse_gain"],atol=1e-10)
        for kind,receipt in [("partitions","plans"),("rotation","selection")]:
            root=OUT/kind
            verify(root/task/(receipt+".json"))
            verify(root/task/"evaluation.json")
            panel=pd.read_csv(root/task/"origins.csv.gz")
            expected=pd.read_csv(root/"summary.csv").query("task==@task").set_index("arm")
            observed=panel.groupby("arm")[["mse","mae"]].mean()
            np.testing.assert_allclose(observed,expected.loc[observed.index,["mse","mae"]],atol=1e-10)
        print(task,"verified")


if __name__=="__main__":
    main()
