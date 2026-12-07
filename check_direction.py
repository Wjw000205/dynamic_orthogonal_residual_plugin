"""Verify artifact chains and live inference against locked chronological replay."""
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

import blend_runtime
from blend_data import Data, TASKS, SEEDS
from direction_runtime import load_predictor
from direction_study import ROOT
from native import sha, write
from train_gain import verify


def latency(d):
    """Single CPU origin, precomputed base, ordinary output, settlement timed separately."""
    fold,seed = d.folds[0],SEEDS[0]
    ticks = np.asarray(d.blocks[fold]["evaluation"][:192])
    x,b,y = [v.cpu() for v in d.batch(ticks)]
    rows = []
    for arm in ("blend","blend_only","full","full_hf"):
        old = arm in ("blend","blend_only")
        loader = blend_runtime.load_predictor if old else load_predictor
        model = loader((d.root if old else ROOT/d.task)/fold/str(seed),arm,"cpu")
        elapsed,updates,j = [],[],0
        for i,t in enumerate(ticks):
            while ticks[j]+96 <= t:
                start = time.perf_counter()
                model.settle(ticks[j],y[j],d.channels,t)
                updates.append(time.perf_counter()-start)
                j += 1
            start = time.perf_counter()
            model.predict(t,x[i],b[i],d.channels,d.channels)
            elapsed.append(time.perf_counter()-start)
        rows.append(dict(task=d.task,fold=fold,seed=seed,arm=arm,
                         predict_ms=float(1000*np.median(elapsed[16:])),
                         settle_ms=float(1000*np.median(updates))))
    return rows


def stream(d, arm):
    folder = ROOT/d.task/d.folds[0]/str(SEEDS[0])
    trace = np.load(folder/"trace.npz")
    expected = dict(zip(trace["ticks"],trace[arm]))
    ticks = np.asarray(d.blocks[d.folds[0]]["evaluation"][:110])
    x,b,y = [t.cpu() for t in d.batch(ticks)]
    new = lambda:load_predictor(folder,arm,"cpu")
    model = new()
    ids = list(d.channels)
    j,checks,worst = 0,0,0.
    elapsed = []
    with tempfile.TemporaryDirectory() as tmp:
        for i,t in enumerate(ticks):
            if i == 85:
                path = Path(tmp)/"state.pt"
                model.save_state(path)
                model = new().load_state(path)
            while ticks[j]+96 <= t:
                model.settle(ticks[j],y[j],ids,t)
                j += 1
            start = time.perf_counter()
            aux = model.predict(t,x[i].flip(-1),b[i].flip(-1),ids[::-1],ids[::-1],return_aux=True)
            elapsed.append(time.perf_counter()-start)
            torch.testing.assert_close(aux["prediction"],aux["base_prediction"]+
                                       aux["component_predictions"].sum(1),atol=1e-10,rtol=0)
            if i == 0:
                try:
                    model.settle(t,y[i],ids,t+95)
                except ValueError:
                    pass
                else:
                    raise AssertionError("Accepted immature label")
            if t in expected:
                q = aux["final_coefficients"][0].flip(-1).T.numpy()
                np.testing.assert_allclose(q,expected[t],atol=2e-5,rtol=2e-5)
                worst = max(worst,float(np.max(np.abs(q-expected[t]))))
                checks += 1
    if checks < 5 or not j:
        raise ValueError("Insufficient live coverage")
    return dict(task=d.task,arm=arm,fold=d.folds[0],seed=SEEDS[0],checks=checks,
                settled=j,max_abs=worst,cpu_aux_ms=float(np.median(elapsed[10:])*1000))


def main():
    torch.set_num_threads(1)
    locks = [ROOT/"summary_lock.json"]
    results = []
    timings = []
    for task in sorted(TASKS):
        d = Data(task)
        timings.extend(latency(d))
        for name in ("training_lock","policy_lock","evaluation"):
            path = ROOT/task/(name+".json")
            verify(path)
            locks.append(path)
        for arm in ("full","full_hf"):
            result = stream(d,arm)
            print(result,flush=True)
            results.append(result)
    verify(locks[0])
    files = {p.as_posix():sha(p) for p in locks+[Path("direction_runtime.py"),Path("check_direction.py")]}
    write(ROOT/"checks.json",dict(files=files,streams=results,cpu_latency=timings))


if __name__ == "__main__":
    main()
