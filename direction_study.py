"""Select on settled calibration windows, lock, then evaluate fixed DCT decisions."""
import argparse
import gzip
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

import blend_policy
import direction_heads
import direction_policy
from blend_data import Data, DEVICE, SEEDS, TASKS
from cross_heads import NAMES
from gain_runtime import read_plans
from k_policy import layout
from native import sha, write
from orthogonal_bands import cosine_basis
from select_k import gather
from train_gain import verify

ROOT = Path("reports_direction")
VERSION = "direction-v1"
U = cosine_basis(96).numpy()
NAMES8 = (*NAMES, "mid_phase")
REF = ("blend", "blend_only")
BANDS = (("low",0,8), ("mid",8,32), ("high",32,96))
SOURCES = ["direction_study.py", "direction_heads.py", "direction_policy.py", "online_policy.py",
           "blend_policy.py", "k_policy.py", "orthogonal_bands.py", "blend_data.py", "select_k.py"]
GZIP = dict(method="gzip", compresslevel=3, mtime=0)


@torch.inference_mode()
def samples(d, model, ticks):
    pred = np.empty((len(ticks), d.c, 8, 96))
    error = np.empty((len(ticks), d.c, 96))
    for i in range(0, len(ticks), 64):
        s = slice(i, i+64)
        x,b,y = d.batch(ticks[s])
        pred[s] = model(x,b).cpu().numpy()
        error[s] = (y.double()-b).mT.cpu().numpy()
    return pred, error


def separate_high(old):
    """Only the sensitivity arm may give a straddling group two decisions."""
    result = []
    for t in old:
        groups = []
        for g in t["groups"]:
            for condition in (False, True):
                cols = [i for i in g["cols"] if (i >= 32) == condition]
                if cols:
                    groups.append(dict(g, cols=cols))
        result.append(dict(groups=groups))
    return result


def prepare(d, fold, seed):
    folder = ROOT/d.task/fold/str(seed)
    w = d.blocks[fold]
    archive = read_plans(d.root/fold/str(seed))
    if (archive["task"],archive["fold"],archive["seed"],archive["channels"],archive["base"]) != (
            d.task,fold,seed,d.channels,d.binding):
        raise ValueError("Archived binding mismatch")
    plans = {k:archive["plans"][k] for k in REF}
    old = plans["blend_only"]
    separate = separate_high(old)
    model = direction_heads.load(folder/"experts.pt", DEVICE)
    periods = []
    last = max(w["fit"]) + 96
    for key in ("p0","p1","p2","p3"):
        ticks = np.asarray(w[key], dtype=np.int64)
        if len(ticks):
            if ticks.min() < last or ticks.max()+96 > min(w["evaluation"]):
                raise ValueError("Unsettled calibration labels")
            last = int(ticks.max()+96)
        p,e = samples(d,model,ticks)
        periods.append((p,e@U))
    plans.update(direction_policy.fit(old, periods))
    plans["full_hf"] = direction_policy.fit(separate, periods)["full"]
    for name, plan in plans.items():
        ref = separate if name == "full_hf" else old
        np.testing.assert_array_equal(layout(plan)[1], layout(ref)[1])
    if [g["action"] for g in layout(plans["guard"])[0]] != [g["action"] for g in layout(old)[0]]:
        raise ValueError("Changed guard action")
    meta = dict(version=VERSION, task=d.task, fold=fold, seed=seed, channels=d.channels,
                history=archive["history"], base=d.binding, start=w["start"], end=w["end"],
                last_settled=last, support=[len(p) for p,_ in periods], actions=NAMES8,
                config=direction_policy.CONFIG, weights=sha(folder/"experts.pt"),
                parent=sha(d.root/fold/str(seed)/"plans.json.gz"), plans=plans)
    path = folder/"plans.json.gz"
    path.write_bytes(gzip.compress(json.dumps(meta,allow_nan=False,separators=(",",":")).encode(),mtime=0))
    return path


def select(task):
    d = Data(task)
    dest = ROOT/task
    locks = [dest/"training_lock.json",d.root/"policy_lock.json",d.root/"training_lock.json"]
    for path in locks:
        verify(path)
    files = {Path(p).as_posix():sha(p) for p in [*SOURCES,*locks,ROOT/"protocol.json"]}
    start = time.perf_counter()
    for fold in d.folds:
        for seed in SEEDS:
            path = prepare(d,fold,seed)
            files[path.as_posix()] = sha(path)
        print(task,fold,"selected",flush=True)
    write(dest/"policy_lock.json",dict(files=files,seconds=time.perf_counter()-start))


def evaluate(d, fold, seed, reference):
    folder = ROOT/d.task/fold/str(seed)
    meta = read_plans(folder)
    ticks = np.array(d.blocks[fold]["evaluation"],dtype=np.int64)
    model = direction_heads.load(folder/"experts.pt",DEVICE)
    p,e = samples(d,model,ticks)
    y = e@U
    base = np.square(e).mean((1,2))
    frames = [pd.DataFrame(dict(origin=ticks,arm="base",mse=base,mae=np.abs(e).mean((1,2)),
                                low=0.,mid=0.,high=0.))]
    records = []
    worst = 0.
    trace = {}
    take = np.unique(np.r_[0,1,95,96,97,len(ticks)-1])
    for arm,plan in meta["plans"].items():
        gs,owner = layout(plan)
        if arm in REF:
            raw = gather(p,plan)
            scales = blend_policy.replay(plan,ticks,raw,y)[0]
            q = raw*scales[:,owner]
        else:
            q,scales = direction_policy.replay(plan,ticks,p,y)
            trace[arm] = q[take]
        err = e-q@U.T
        panel = pd.DataFrame(dict(origin=ticks,arm=arm,mse=np.square(err).mean((1,2)),
                                  mae=np.abs(err).mean((1,2))))
        gains = q*(2*y-q)
        for name,l,r in BANDS:
            panel[name] = gains[:,:,l:r].sum((1,2))/(96*d.c)
        np.testing.assert_allclose(panel[["low","mid","high"]].sum(axis=1),base-panel.mse,atol=1e-10,rtol=0)
        np.testing.assert_allclose(np.square(q-y).mean((1,2)),panel.mse,atol=1e-10,rtol=0)
        frames.append(panel)
        cross = (q*y).mean(0)/(96*d.c)
        power = np.square(q).mean(0)/(96*d.c)
        offset = len(records)
        for c,t in enumerate(plan):
            for g in t["groups"]:
                cols = g["cols"]
                j = owner[c,cols[0]]
                v = scales[:,j]
                a,b = cross[c,cols].sum(),power[c,cols].sum()
                records.append(dict(channel=d.channels[c],arm=arm,left=cols[0],right=cols[-1]+1,
                    expert=NAMES8[g["action"]],fallback=NAMES8[g.get("fallback",0)] if g["action"]==7 else "",
                    prior=g["alpha"],active=float((v>0).mean()),mean_alpha=v.mean(),
                    exits=int(((v[1:]==0)&(v[:-1]>0)).sum()),returns=int(((v[1:]>0)&(v[:-1]==0)).sum()),
                    inner=a,power=b,gain=2*a-b,n=len(ticks)))
        np.testing.assert_allclose(sum(r["gain"] for r in records[offset:]),(base-panel.mse).mean(),atol=1e-10)
    panel = pd.concat(frames,ignore_index=True)
    for arm in ("base",*REF):
        ref = reference[(reference.arm==arm)&(reference.seed==seed)].sort_values("origin")
        got = panel[panel.arm==arm]
        np.testing.assert_array_equal(ref.origin,got.origin)
        diff = got[["mse","mae"]].to_numpy()-ref[["mse","mae"]].to_numpy()
        if arm == "base":
            np.testing.assert_allclose(diff,0.,atol=1e-10,rtol=0)
        elif not np.isfinite(diff).all():
            raise ArithmeticError("Invalid retrained reference")
        worst = max(worst,float(np.abs(diff).max()))
    np.savez_compressed(folder/"trace.npz",ticks=ticks[take],**trace)
    return panel.assign(fold=fold,seed=seed),pd.DataFrame(records).assign(fold=fold,seed=seed),worst


def score(task):
    d = Data(task)
    dest = ROOT/task
    locks = [dest/"training_lock.json",dest/"policy_lock.json",d.root/"evaluation.json"]
    for path in locks:
        verify(path)
    files = {p.as_posix():sha(p) for p in locks}
    start = time.perf_counter()
    worst = 0.
    for fold in d.folds:
        ref = pd.read_csv(d.root/fold/"origins.csv.gz",usecols=["arm","seed","origin","mse","mae"])
        results = []
        for seed in SEEDS:
            result = evaluate(d,fold,seed,ref)
            results.append(result)
            worst = max(worst,result[2])
            path = dest/fold/str(seed)/"trace.npz"
            files[path.as_posix()] = sha(path)
        for i,name in enumerate(("origins","groups")):
            path = dest/fold/(name+".csv.gz")
            pd.concat([r[i] for r in results]).to_csv(path,index=False,compression=GZIP)
            files[path.as_posix()] = sha(path)
        print(task,fold,"scored",flush=True)
    write(dest/"evaluation.json",dict(files=files,max_archive_difference=worst,seconds=time.perf_counter()-start))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=["select","score"])
    parser.add_argument("tasks",nargs="*")
    args = parser.parse_args()
    torch.set_num_threads(1)
    np.testing.assert_allclose(U.T@U,np.eye(96),atol=1e-12)
    with threadpool_limits(limits=1,user_api="blas"):
        for task in args.tasks or sorted(TASKS):
            (select if args.stage=="select" else score)(task)
