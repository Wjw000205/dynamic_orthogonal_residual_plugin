"""Check new vs historical control scores and their complete matched origin grids."""
import argparse
from pathlib import Path

import pandas as pd

from blend_data import ROOT,TASKS,SEEDS
from native import sha,write
from oci_study import read
from replay_blend_controls import compare,ARMS
from train_gain import verify


def audit(task):
    root=ROOT/task
    selection=verify(root/"control_selection.json")
    record=verify(root/"controls.json")
    training=verify(root/"training_lock.json")
    if record["folds"]!=training["folds"] or record["arms"]!=["base",*ARMS]:
        raise ValueError("Control recipe or folds changed")
    if selection["files"][(root/"training_lock.json").as_posix()]!=sha(root/"training_lock.json"):
        raise ValueError("Control references a different fit")
    frames=[]
    for fold in record["folds"]:
        d=root/fold
        frame=pd.read_csv(d/"controls.csv.gz",float_precision="round_trip")
        origins=read(d/"windows.json")["evaluation"]
        key=["origin","seed","arm"]
        expected=pd.MultiIndex.from_product([origins,SEEDS,record["arms"]],names=key)
        actual=pd.MultiIndex.from_frame(frame[key])
        if (set(frame.fold)!={fold} or len(expected)!=len(actual) or len(expected.difference(actual))
                or not frame[["mse","mae"]].ge(0.).all().all()):
            raise ValueError(f"Unexpected origin grid or losses in {d}")
        frames.append(frame)
    panel=pd.concat(frames,ignore_index=True)
    if panel.groupby("origin").fold.nunique().max()!=1:
        raise ValueError("Origin reused across folds")
    check,_=compare(task,panel,record["folds"])
    stored=pd.read_csv(root/"control_replay.csv",float_precision="round_trip")
    pd.testing.assert_frame_equal(check,stored,check_exact=False,atol=1e-14,rtol=1e-13)
    return check.assign(task=task,n_origins=panel.origin.nunique(),
                        mean_mse_delta=check.mse-check.mse_old,mean_mae_delta=check.mae-check.mae_old)


def main(save):
    out=pd.concat([audit(task) for task in TASKS],ignore_index=True)
    path=ROOT/"control_parity.csv"
    if save:
        out.to_csv(path,index=False)
    pd.testing.assert_frame_equal(out,pd.read_csv(path,float_precision="round_trip"),check_exact=True)
    paths=[Path(__file__).resolve().relative_to(Path.cwd()),path]
    for task in TASKS:
        paths.extend(ROOT/task/name for name in ("training_lock.json","control_selection.json","controls.json"))
    receipt=dict(files={p.as_posix():sha(p) for p in paths})
    lock=ROOT/"control_check.json"
    if save:
        write(lock,receipt)
    if verify(lock)!=receipt:
        raise ValueError("Changed receipt")
    print(out[["mean_mse_delta","mean_mae_delta","max_abs_mse","max_abs_mae"]].abs().max())


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save",action="store_true",help="Write the verified comparison tables")
    main(parser.parse_args().save)
