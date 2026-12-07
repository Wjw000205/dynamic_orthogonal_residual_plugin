"""Chronological CPU replay against paired, batched predictions on the first evaluation block."""
import argparse
from collections import deque
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import torch

from k_data import Data, ROOT, SEEDS, TASKS
from k_runtime import load_predictor
from gain_runtime import read_plans
from k_policy import layout, replay as batch_replay
from select_k import gather, observations
from native import sha, write
from train_gain import verify

N = 193
ARMS = ("adaptive", "ridge")
TOL = dict(alpha=(2e-5, 0.), same_raw=(1e-10, 0.), mass=(1e-12, 0.), risk=(1e-7, 2e-5),
           reconstruction=(1e-10, 0.), projection=(1e-10, 0.), orthogonality=(1e-10, 0.))


def replay(data, ticks, batches, folder, arm, panel, trace, resume, gpu):
    model = load_predictor(folder, arm)
    if model.channels != tuple(data.channels) or model.base != data.binding:
        raise ValueError("Native identity mismatch")
    scores = panel[panel.arm==arm].set_index("origin").loc[ticks,["mse","mae"]]
    np.testing.assert_array_equal(scores.index, ticks)
    snapshots = {int(t):i for i,t in enumerate(trace["ticks"]) if t<=ticks[-1]}
    count = len(snapshots)
    peak = {}
    raw_cpu, alpha_cpu, exceptions = [], [], []
    plans = read_plans(folder)["plans"][arm]
    groups_flat,owner = layout(plans)

    def compare(name, actual, expected, kind=None):
        atol,rtol = TOL[kind or name]
        actual,expected=map(np.asarray,(actual,expected))
        if not np.isfinite(actual).all() or not np.isfinite(expected).all():
            raise ValueError("Nonfinite "+name)
        np.testing.assert_allclose(actual,expected,atol=atol,rtol=rtol,
                                   err_msg=f"{folder} {arm} {tick} {name}")
        peak[name] = max(peak.get(name,0.),float(np.max(np.abs(actual-expected))))

    channels = data.channels
    ids = channels[-2:] + channels[:-2]
    x,b,y = batches
    pending = deque()
    settled = 0
    for i,tick in enumerate(ticks):
        if i==96:
            model.save_state(resume)
            model = load_predictor(folder,arm).load_state(resume)
        while pending and ticks[pending[0]]+96<=tick:
            j = pending.popleft()
            model.settle(ticks[j],np.roll(y[j],2,axis=1),ids,ticks[j]+96)
            settled += 1
        out = model.predict(tick,x[i,:,::-1].copy(),np.roll(b[i],2,axis=1),channels[::-1],ids,True)
        raw_cpu.append(np.roll(out["raw_coefficients"][0].numpy().T,-2,axis=0))
        alpha_cpu.append(np.roll(out["alpha"].numpy(),-2,axis=0))
        if model.tracks_feedback:
            pending.append(i)
        parts = out["component_predictions"][0]
        compare("reconstruction",out["prediction"],out["base_prediction"]+parts.sum(0))
        mask = ~out["online"]
        torch.testing.assert_close(out["alpha"][mask],out["prior"][mask],atol=0,rtol=0)
        if tick in snapshots:
            k = snapshots.pop(tick)
            gap=np.abs(alpha_cpu[-1]-trace[arm][k])
            peak["alpha"]=max(peak.get("alpha",0.),float(gap.max()))
            # Keep the original cross-device tolerance. Diagnose any exceptions
            # by independently replaying the CPU and GPU coefficient streams.
            for c,j in np.argwhere(gap>TOL["alpha"][0]):
                g=groups_flat[owner[c,j]]
                exceptions.append(dict(tick=int(tick),channel=channels[c],column=int(j),
                                       expert=g["action"],cpu=float(alpha_cpu[-1][c,j]),
                                       gpu=float(trace[arm][k,c,j])))
            if model.tracks_feedback:
                compare("mass",out["mass"],trace["mass"][k])
            groups = torch.arange(len(parts))[:,None,None]
            coeff = (out["owner"][None]==groups)*out["final_coefficients"][0].T
            compare("projection",parts.mT@model.dct,coeff)
            gram = parts.permute(2,0,1)@parts.permute(2,1,0)
            compare("orthogonality",gram,torch.diag_embed(gram.diagonal(dim1=1,dim2=2)))
        error = np.roll(out["prediction"][0].numpy(),-2,axis=1)-y[i]
        compare("mse",np.mean(error**2),scores.iloc[i].mse,"risk")
        compare("mae",np.mean(np.abs(error)),scores.iloc[i].mae,"risk")
    if snapshots or not count or (model.tracks_feedback and not settled):
        raise ValueError("Missing trace points or settlements")
    target=(y[:len(ticks)].astype(float)-b[:len(ticks)]).transpose(0,2,1)@model.dct.numpy()
    raw_cpu=np.stack(raw_cpu)
    raw_gpu=gather(gpu,plans)
    c_weights,_,_=batch_replay(plans,ticks,raw_cpu,target)
    g_weights,_,_=batch_replay(plans,ticks,raw_gpu,target)
    compare("cpu_given_same_raw",c_weights[:,owner],alpha_cpu,"same_raw")
    keep=trace["ticks"]<=ticks[-1]
    ix=np.searchsorted(ticks,trace["ticks"][keep])
    compare("gpu_given_same_raw",g_weights[ix][:,owner],trace[arm][keep],"same_raw")
    peak["raw_cpu_gpu"]=float(np.max(np.abs(raw_cpu-raw_gpu)))
    for r in exceptions:
        c=channels.index(r["channel"])
        cols=groups_flat[owner[c,r["column"]]]["cols"]
        ok=ticks+96<=r["tick"]
        r["settled_raw_gap"]=float(np.max(np.abs(raw_cpu[ok,c][:,cols]-raw_gpu[ok,c][:,cols])))
        r["same_raw_reconstruction"]=float(c_weights[np.searchsorted(ticks,r["tick"]),owner[c,r["column"]]])
    return dict(task=data.task,fold=folder.parent.name,seed=int(folder.name),arm=arm,origins=len(ticks),
                first=int(ticks[0]),last=int(ticks[-1]),settled=settled,trace_points=count,
                active_stream=model.tracks_feedback,max_abs=peak,alpha_exceptions=exceptions)


@torch.inference_mode()
def check(task):
    data = Data(task)
    f = data.folds[0]
    root = ROOT/task
    ticks = np.asarray(data.blocks[f]["evaluation"],dtype=np.int64)
    if len(ticks)<N:
        raise ValueError("Short evaluation block")
    # Match the scoring batch size, including all members of the last partial replay batch.
    batches = [data.batch(ticks[i:i+64]) for i in range(0,N,64)]
    batch = tuple(torch.cat(parts).cpu().numpy() for parts in zip(*batches))
    path = root/f/"origins.csv.gz"
    panel = pd.read_csv(path)
    files = {path.as_posix():sha(path)}
    rows = []
    with TemporaryDirectory() as tmp:
        for seed in SEEDS:
            folder = root/f/str(seed)
            for p in (folder/"trace.npz",folder/"plans.json.gz",folder/"heads.pt",folder.parent/"ridge.pt"):
                files[p.as_posix()] = sha(p)
            with np.load(folder/"trace.npz",allow_pickle=False) as saved:
                trace = dict(saved)
            gpu=observations(data,folder,ticks[:256])[0][:N]
            for arm in ARMS:
                row = replay(data,ticks[:N],batch,folder,arm,panel[panel.seed==seed],trace,Path(tmp)/"resume.pt",gpu)
                rows.append(row)
                print(task,seed,arm,row["max_abs"]["mse"],flush=True)
    write(root/"runtime_check.json",dict(files=files,rows=rows,sources=sources()))


def sources():
    return {p:sha(p) for p in (
        "check_k_runtime.py","k_data.py","k_runtime.py","cross_heads.py","cross_runtime.py",
        "gain_heads.py","gain_runtime.py","online_runtime.py","online_policy.py","orthogonal_bands.py",
        "k_policy.py","select_k.py","score_k.py")}


def combine():
    records,files = [],{}
    for task in TASKS:
        p = ROOT/task/"runtime_check.json"
        rec = verify(p)
        if rec["sources"]!=sources():
            raise ValueError("Changed runtime inputs")
        files[p.as_posix()] = sha(p)
        files.update(rec["files"])
        records.extend(rec["rows"])
    maxima = {k:max(row["max_abs"].get(k,0.) for row in records)
              for k in set().union(*(row["max_abs"].keys() for row in records))}
    n_bad=sum(len(r["alpha_exceptions"]) for r in records)
    status="cross_device_alpha_exception" if n_bad else "passed"
    write(ROOT/"runtime_check.json",dict(status=status,alpha_exceptions=n_bad,
        same_raw_checks="passed",risk_checks="passed",torch=str(torch.__version__),plugin_device="cpu",
        restore_before_index=96,tolerance_atol_rtol=TOL,files=files,sources=sources(),rows=records,max_abs=maxima))
    print(maxima)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tasks",nargs="*")
    args=parser.parse_args()
    torch.set_num_threads(1)
    for task in args.tasks or TASKS:
        if task not in TASKS:
            parser.error("Unknown task "+task)
        check(task)
    if all((ROOT/t/"runtime_check.json").exists() for t in TASKS):
        combine()
