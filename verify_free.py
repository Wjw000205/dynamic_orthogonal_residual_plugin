"""Read-only checks for the exploratory moving-transition experiment."""
import gzip
import json

import numpy as np
import pandas as pd

from cross_geometry import ALL,REFERENCE,directory,folds
from cross_study import ROOT,SEEDS
from free_cuts import OUT,choose,compile_plan
from gain_runtime import read_plans
from native import sha
from oci_study import read
from train_gain import verify


def main():
    lock=verify(OUT/"summary_lock.json")
    if lock["tasks"]!=ALL or lock["source"]!=sha("summarize_free.py"):
        raise ValueError("Changed summary")
    recipe=read("reports_cal/attenuation.json")["models"]["soft_ridge"]["cal"]
    table=pd.read_csv(OUT/"by_fold_seed.csv")
    for task in ALL:
        d=OUT/task
        verify(d/"selection.json")
        receipt=verify(d/"evaluation.json")
        if receipt["max_replay_error"]>1e-8:
            raise ArithmeticError("Anchored replay discrepancy")
        scores=pd.read_csv(d/"origins.csv.gz")
        edges=pd.read_csv(d/"boundaries.csv")
        root=directory(task)
        for fold in folds(task):
            expected=read(root/fold/"windows.json")["evaluation"]
            for seed in SEEDS:
                folder=root/fold/str(seed)
                plan,rows=choose(folder,read_plans(folder),task==REFERENCE,recipe)
                compile_plan(plan)
                stored=json.loads(gzip.decompress((d/f"{fold}_{seed}.json.gz").read_bytes()))
                if stored!=plan:
                    raise ValueError("Calibration-only replay failed")
                sub=edges[(edges.fold==fold)&(edges.seed==seed)]
                cols=[f"cut{i}" for i in range(1,7)]
                np.testing.assert_array_equal(sub[cols],pd.DataFrame(rows)[cols])
                z=scores[(scores.fold==fold)&(scores.seed==seed)]
                np.testing.assert_array_equal(z.origin,expected)
                r=table[(table.task==task)&(table.fold==fold)&(table.seed==seed)&(table.arm=="free")]
                np.testing.assert_allclose(z[["mse","mae"]].mean(),r[["mse","mae"]].iloc[0],atol=1e-12)
        if scores.groupby(["fold","origin"]).mse.std().max()>1e-12:
            raise ValueError("Unexpected stochastic ridge predictions")
        print(task,"all cuts regenerated from past-only inputs; matched scores verified")


if __name__=="__main__":
    main()
