"""Replay from the bundled base weights, without the original machine's Weather cache."""
import argparse
import hashlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from adaptive_data import OUT, PLAN
from native import sha
from oci_runtime import Bank, Model
from oci_study import DEVICE, read
from score_adaptive import evaluate
from select_adaptive import verify
from train_adaptive import EXTRA, fit
from train_weather_split import anchor_path
from vendor.DLinear.models.DLinear import Model as DLinear
from weather_roll_data import BANK, Timeline, encoded


class Archive:
    batch = Timeline.batch

    def __init__(self):
        data = OUT/"data"
        self.identity = read(OUT/"timeline.json")
        code = Path("vendor/DLinear/models/DLinear.py").read_bytes().replace(b"\r\n",b"\n")
        if self.identity["code"] not in {hashlib.sha256(c).hexdigest() for c in (code,code.replace(b"\n",b"\r\n"))}:
            raise ValueError("DLinear source mismatch")
        files = {data/k:v for k,v in self.identity["data"].items()}
        files.update({BANK:self.identity["bank"],data/"native.json":self.identity["config"],
                      data/"dlinear.pth":self.identity["base_checkpoint"]})
        for path,digest in files.items():
            if sha(path)!=digest:
                raise ValueError(f"Changed input {path}")
        self.base = DLinear(SimpleNamespace(**read(data/"native.json")))
        self.base.load_state_dict(torch.load(data/"dlinear.pth",map_location="cpu",weights_only=True))
        self.base.to(DEVICE).eval().requires_grad_(False)
        self.bank = Bank.load(BANK).to(DEVICE)
        self.series = np.load(data/"series.npy",mmap_mode="r")
        self.ticks = np.load(data/"timestamps.npy").astype("datetime64[s]").astype("int64")//600

    def indices(self,fold,part):
        ticks = read(OUT/fold/"windows.json")[part]
        ids = np.searchsorted(self.ticks,ticks)
        np.testing.assert_array_equal(self.ticks[ids],ticks)
        return ids


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fold",choices=[f"2021-{i:02d}" for i in range(7,13)])
    parser.add_argument("--seed",type=int,choices=PLAN["seeds"])
    parser.add_argument("--refit",type=Path,help="Train fresh candidate weights in a separate directory instead of replaying scores")
    args = parser.parse_args()
    verify(OUT/"training_lock.json")
    verify(OUT/"policy_lock.json")
    t = Archive()
    if args.refit is None:
        path = OUT/"origins.csv.gz"
        if sha(path)!=read(OUT/"evaluation.json")["files"][path.name]:
            raise ValueError("Changed evaluation panel")
        stored = pd.read_csv(path)
    for folder in sorted(OUT.glob("2021-*/20??")):
        fold,seed = folder.parent.name,int(folder.name)
        if (args.fold and fold!=args.fold) or (args.seed and seed!=args.seed):
            continue
        identity = read(folder/"union.json")["inputs"]
        if sha(folder.parent/"windows.json")!=identity["windows"] or sha(anchor_path(seed))!=identity["anchor"]:
            raise ValueError("Changed windows or encoder")
        if args.refit is not None:
            dest = args.refit/fold/str(seed)
            dest.mkdir(parents=True,exist_ok=False)
            anchor = Model.load(anchor_path(seed)).to(DEVICE)
            train,val = [encoded(t,t.indices(fold,key),anchor) for key in ("fit","select")]
            for name in PLAN["candidates"]+[EXTRA]:
                fit(dest,name,seed,anchor,t.bank,train,val,identity)
                old,new = [read(p/(name+".json")) for p in (folder,dest)]
                print(fold,seed,name,"epoch",old["epoch"],new["epoch"],"select difference",new["select"]-old["select"])
            del train,val
            continue
        actual = evaluate(t,fold,seed,t.indices(fold,"evaluation"))[0].reset_index(drop=True)
        expected = stored[(stored.fold==fold)&(stored.seed==seed)].reset_index(drop=True)
        for key in ("fold","seed","arm","origin","state","K","active_K","mixed"):
            np.testing.assert_array_equal(actual[key],expected[key])
        error = (actual[["mse","mae"]]-expected[["mse","mae"]]).abs()
        np.testing.assert_allclose(actual[["mse","mae"]],expected[["mse","mae"]],rtol=2e-5,atol=2e-6)
        print(fold,seed,len(actual),"max abs MSE/MAE difference",error.max().max(),flush=True)


if __name__=="__main__":
    main()
