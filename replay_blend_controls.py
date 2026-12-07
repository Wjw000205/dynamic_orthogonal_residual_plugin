"""Run the previous frozen decision rules on the newly trained common experts.

Historical scores are read only after the new plans are locked and scored.
No previous controls.json.gz is used as a source of decisions.
"""
import argparse

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from blend_data import Data, PREVIOUS, TASKS, SEEDS
from native import sha, write
from replay_k_controls import ARMS, lock_plans, score
from train_gain import verify


def compare(task, frame, folds):
    old_root = PREVIOUS / task
    lock = old_root / "controls.json"
    record = verify(lock)
    files = {lock.as_posix():sha(lock)}
    frames = []
    for fold in folds:
        path = old_root / fold / "controls.csv.gz"
        if record["files"][path.as_posix()] != sha(path):
            raise ValueError("Changed archived control panel")
        files[path.as_posix()] = sha(path)
        frames.append(pd.read_csv(path))
    keys = ["fold","seed","origin","arm"]
    matched = frame.merge(pd.concat(frames), on=keys, how="outer", indicator=True,
                          validate="one_to_one", suffixes=("", "_old"))
    if not (matched._merge=="both").all() or set(frame.arm)!={"base",*ARMS}:
        raise ValueError("Unmatched controls")
    for metric in ("mse","mae"):
        matched[metric+"_abs"] = (matched[metric]-matched[metric+"_old"]).abs()
    exact = matched[matched.arm.isin(["base","online_fixed_ridge","free"])]
    np.testing.assert_allclose(exact[["mse","mae"]],exact[["mse_old","mae_old"]],atol=1e-9,rtol=1e-9)
    summary = matched.groupby("arm",as_index=False).agg(
        mse=("mse","mean"), mse_old=("mse_old","mean"), max_abs_mse=("mse_abs","max"),
        mae=("mae","mean"), mae_old=("mae_old","mean"), max_abs_mae=("mae_abs","max"))
    return summary,files


def run(task):
    data = Data(task)
    root = data.root
    receipt = root / "controls.json"
    if receipt.exists():
        verify(receipt)
        verify(root / "control_selection.json")
        print(task,"verified controls",flush=True)
        return
    lock_plans(data)
    selection = root / "control_selection.json"
    verify(selection)
    files = {selection.as_posix():sha(selection),"replay_blend_controls.py":sha(__file__)}
    frames = []
    for fold in data.folds:
        path = root / fold / "controls.csv.gz"
        panel = pd.concat([score(data,fold,seed) for seed in SEEDS],ignore_index=True)
        panel.to_csv(path,index=False,compression=dict(method="gzip",mtime=0,compresslevel=3))
        files[path.as_posix()] = sha(path)
        frames.append(panel)
        print(task,fold,"scored",flush=True)
    audit, old = compare(task,pd.concat(frames,ignore_index=True),data.folds)
    path = root / "control_replay.csv"
    audit.to_csv(path,index=False)
    files[path.as_posix()] = sha(path)
    write(receipt,dict(files={**files,**old},arms=["base",*ARMS],folds=data.folds))
    verify(receipt)
    print(task,"verified all paired controls",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tasks",nargs="+",choices=TASKS)
    torch.set_num_threads(1)
    with threadpool_limits(limits=1,user_api="blas"):
        for task in parser.parse_args().tasks:
            run(task)
