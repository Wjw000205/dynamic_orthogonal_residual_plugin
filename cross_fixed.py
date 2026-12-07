"""Post-hoc fixed-group controls using the locked predictions, priors and feedback law."""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

import cross_heads
import gain_heads
from cal_policy import apply, describe
from cal_runtime import Maps
from cross_study import Data, ROOT, SEEDS, TASKS
from fit_calibration import matrix
from gain_runtime import bundle_from, read_plans
from native import sha, write
from oci_study import DEVICE, read
from online_data import Timeline
from score_online import calibrate
from soft_policy import history, pool, refine
from train_gain import verify

REFERENCE = "weather_DLinear_96"
OUT = ROOT / "fixed"
PAIRS = [
    ("online_fixed", "online"),
    ("online_fixed_matched", "online"),
    ("online_fixed_ridge", "online_ridge"),
]


def fixed_plans(folder, manifest, models, reference):
    record = read(folder/("selection.json" if reference else "fit.json"))
    prior = record["inputs" if reference else "identity"]["prior"]
    previous = []
    for path, digest in prior.items():
        if sha(path) != digest:
            raise ValueError("Changed calibration evidence")
        previous.append(matrix(path))
    current = matrix(folder/"calibration.npz")
    pooled, mass = history(previous)
    original = manifest["plans"]
    output = dict(online=original["cal"], online_ridge=original["cal_ridge"],
                  online_fixed=original["cal_fixed"], online_fixed_matched=[], online_fixed_ridge=[])
    for c, fixed in enumerate(original["cal_fixed"]):
        match, scale = [pool(current,c,n,pooled,mass) for n in (3,4)]
        for limit, source, name in [(7,"soft","online_fixed_matched"),(5,"soft_ridge","online_fixed_ridge")]:
            selected = refine(fixed,match,scale,limit=limit)
            features = describe(selected,c,current,previous)
            if limit == 7:
                reproduced = apply(selected,features,models["soft_fixed"]["cal"])
                for a,b in zip(reproduced["groups"],fixed["groups"],strict=True):
                    if a["action"] != b["action"] or abs(a["alpha"]-b["alpha"]) > 1e-10:
                        raise ValueError("Fixed mixed prior did not replay")
            output[name].append(apply(selected,features,models[source]["cal"]))
    return output


@torch.inference_mode()
def score(data, root, task, fold, seed, ticks, models):
    reference = task == REFERENCE
    folder = root/fold/str(seed)
    manifest = read_plans(folder)
    plans = fixed_plans(folder,manifest,models,reference)
    dest = OUT/task/fold
    dest.mkdir(parents=True,exist_ok=True)
    path = dest/f"plans_{seed}.json.gz"
    path.write_bytes(gzip.compress(json.dumps(plans,allow_nan=False).encode(),mtime=0))
    maps = Maps(plans,DEVICE)
    experts = (gain_heads if reference else cross_heads).load(bundle_from(folder,manifest),DEVICE)
    ids = np.searchsorted(data.ticks,ticks) if reference else ticks
    raw, target = [], []
    for i in range(0,len(ids),64):
        x,b,y = data.batch(ids[i:i+64])
        raw.append(maps.raw_coefficients(experts(x,b))[...,:8].cpu().numpy())
        target.append(maps.rotate_target((y.double()-b).mT @ maps.dct)[...,:8].cpu().numpy())
    raw, target = np.concatenate(raw),np.concatenate(target)
    columns = [v[...,:8].cpu().numpy() for v in (maps.owner,maps.alpha,maps.selected_action)]
    weights = np.stack([
        calibrate(ticks,raw[:,k],target[:,k],*(v[k] for v in columns),["family"])[0]["family"]
        for k in range(len(plans))
    ],axis=1)
    frames = []
    for i in range(0,len(ids),64):
        sl = slice(i,i+64)
        x,b,y = data.batch(ids[sl])
        residual = (y.double()-b).mT
        pred = maps.coefficients(experts(x,b))
        pred[...,:8] = torch.as_tensor(raw[sl]*weights[sl],device=DEVICE)
        err = residual[:,None]-maps.synthesize(pred)
        truth = maps.rotate_target(residual @ maps.dct)
        gain = (2*truth-pred)*pred
        low, high = [g.sum(-1).mean(-1)/96 for g in (gain[...,:8],gain[...,8:])]
        mse = err.square().mean((2,3))
        torch.testing.assert_close(low+high,residual.square().mean((1,2))[:,None]-mse,rtol=0,atol=1e-10)
        values = torch.stack((mse,err.abs().mean((2,3)),low,high),-1)
        frame = pd.DataFrame(values.cpu().numpy().reshape(-1,4),columns=["mse","mae","low","high"])
        frame["origin"] = np.repeat(ticks[sl],len(plans))
        frame["arm"] = np.tile(list(plans),len(x))
        frames.append(frame)
    return pd.concat(frames,ignore_index=True).assign(task=task,fold=fold,seed=seed),path


def summary(frame, keys):
    cols = ["mse","mae","low","high"]
    groups = frame.groupby(["task",*keys,"arm"])
    means = groups[cols].mean().join(groups.origin.nunique().rename("n_origins")).reset_index()
    output = []
    for arm, source in PAIRS:
        pair = means[means.arm==arm].merge(means[means.arm==source],on=["task",*keys,"n_origins"],
                                             suffixes=("","_dynamic"),validate="one_to_one")
        for k in cols:
            sign = 1 if k in ("mse","mae") else -1
            pair[k+"_fixed_advantage"] = sign*(pair[k+"_dynamic"]-pair[k])
        np.testing.assert_allclose(pair.mse_fixed_advantage,pair.low_fixed_advantage+pair.high_fixed_advantage,atol=1e-10)
        output.append(pair)
    return pd.concat(output,ignore_index=True)


def run(task):
    reference = task==REFERENCE
    root = Path("reports_online") if reference else ROOT/task
    lock = verify(root/"policy_lock.json")
    verify(root/"evaluation.json")
    folds = read(root/"protocol.json")["months"] if reference else lock["folds"]
    data = Timeline() if reference else Data(task)
    models = read("reports_cal/attenuation.json")["models"]
    inputs = [root/"policy_lock.json",root/"evaluation.json",Path("reports_cal/attenuation.json")]
    sources = [Path(k+".py") for k in ("cross_fixed","cross_study","cross_heads","gain_heads","score_online",
                                        "cal_policy","soft_policy","online_policy","cal_runtime","soft_runtime","gain_runtime")]
    files = {}
    all_scores = []
    worst = 0.
    for fold in folds:
        ticks = np.asarray(read(root/fold/"windows.json")["evaluation"],dtype=np.int64)
        parts = []
        for seed in SEEDS:
            frame,path = score(data,root,task,fold,seed,ticks,models)
            files[path.as_posix()] = sha(path)
            parts.append(frame)
        scores = pd.concat(parts,ignore_index=True)
        original = pd.read_csv(root/fold/"origins.csv.gz")
        def values(df):
            return df[df.arm.isin(["online","online_ridge"])].set_index(["seed","origin","arm"]).sort_index()[["mse","mae"]]
        a,b = values(original),values(scores)
        pd.testing.assert_index_equal(a.index,b.index)
        np.testing.assert_allclose(a,b,rtol=0,atol=1e-10)
        worst = max(worst,float((a-b).abs().to_numpy().max()))
        path = OUT/task/fold/"origins.csv.gz"
        scores.to_csv(path,index=False,compression=dict(method="gzip",mtime=0,compresslevel=3))
        files[path.as_posix()] = sha(path)
        all_scores.append(scores)
        print(task,fold,"paired",flush=True)
    scores = pd.concat(all_scores,ignore_index=True)
    for name,keys in [("summary",[]),("by_seed",["seed"]),("by_fold",["fold"]),("by_fold_seed",["fold","seed"])]:
        path = OUT/task/(name+".csv")
        summary(scores,keys).to_csv(path,index=False)
        files[path.as_posix()] = sha(path)
    write(OUT/task/"receipt.json",dict(post_hoc=True,max_replay_error=worst,
          inputs={p.as_posix():sha(p) for p in inputs+sources},files=files))
    print(summary(scores,[])[["arm","mse","mse_dynamic","mse_fixed_advantage"]],flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tasks",nargs="+",choices=[*TASKS,REFERENCE])
    torch.set_num_threads(1)
    with threadpool_limits(limits=1,user_api="blas"):
        for task in parser.parse_args().tasks:
            run(task)
