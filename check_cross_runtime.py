"""Replay the first 193 eligible origins of each task's first evaluation block."""
from collections import deque
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import torch

from cross_runtime import load_predictor
from cross_study import Data, ROOT, SEEDS, TASKS
from native import sha, write
from train_gain import verify

COUNT = 193
ARMS = ("online_ridge", "online")
TOL = dict(alpha=(2e-5, 0.), mass=(1e-12, 0.), risk=(1e-7, 2e-5), reconstruction=(1e-10, 0.))


def replay(data, ticks, folder, arm, panel, trace, resume):
    model = load_predictor(folder, arm)
    reference = panel.loc[panel.arm == arm].set_index("origin").loc[ticks, ["mse", "mae"]]
    if not np.array_equal(reference.index, ticks):
        raise ValueError("Unpaired replay scores")
    sparse = {int(t): i for i, t in enumerate(trace["ticks"]) if t <= ticks[-1]}
    trace_count = len(sparse)
    pending = deque()
    settled = 0
    peak = {}

    def compare(metric, actual, expected, kind=None):
        atol, rtol = TOL[kind or metric]
        if not np.isfinite(actual).all() or not np.isfinite(expected).all():
            raise ValueError(f"Nonfinite {metric}")
        np.testing.assert_allclose(actual, expected, atol=atol, rtol=rtol,
                                   err_msg=f"{folder} {arm} {tick} {metric}")
        peak[metric] = max(peak.get(metric, 0.), float(np.max(np.abs(actual-expected))))

    # Reverse input channels and roll target channels throughout the replay.
    # The archived scores were computed in canonical order.
    channels = data.channels
    target_ids = channels[-2:] + channels[:-2]
    for i, tick in enumerate(ticks):
        if i == 96:
            model.save_state(resume)
            model = load_predictor(folder, arm).load_state(resume)
        while pending and pending[0]+96 <= tick:
            past = pending.popleft()
            pos = past-data.ticks[0]
            model.settle(past, np.roll(data.x[pos:pos+96], 2, axis=1), target_ids, past+96)
            settled += 1
        pos = tick-data.ticks[0]
        x = data.x[pos-model.history:pos, ::-1].copy()
        b = np.roll(data.b[pos], 2, axis=1)
        out = model.predict(tick, x, b, channels[::-1], target_ids, True)
        pending.append(tick)
        matured = ticks[:i][ticks[:i]+96 <= tick]
        compare("mass", out["mass"], np.exp2(-(tick-matured-96)/288).sum()/96)
        if tick in sparse:
            k = sparse.pop(tick)
            compare("trace_mass", out["mass"], trace["mass"][k], "mass")
            compare("alpha", np.roll(out["alpha"][:, :8].numpy(), -2, axis=0), trace[arm][k])
        if not torch.equal(out["alpha"][:, 8:], out["prior"][:, 8:]):
            raise ArithmeticError("High-frequency strength changed during replay")
        compare("reconstruction", out["prediction"].numpy(),
                (out["base_prediction"]+out["component_predictions"].sum(1)).numpy())
        # The current target appears only after prediction. Feedback enters via settle().
        error = np.roll(out["prediction"][0].numpy(), -2, axis=1) - data.x[pos:pos+96]
        compare("mse", np.mean(error**2), reference.iloc[i].mse, "risk")
        compare("mae", np.mean(np.abs(error)), reference.iloc[i].mae, "risk")
    if sparse or "alpha" not in peak or not settled:
        raise ValueError("Incomplete trace or missing settled labels")
    return dict(task=data.task, fold=folder.parent.name, seed=int(folder.name), arm=arm,
                origins=len(ticks), first=int(ticks[0]), last=int(ticks[-1]), settled=settled,
                trace_points=trace_count, max_abs=peak)


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    rows, files = [], {}
    with TemporaryDirectory() as tmp:
        for task in TASKS:
            data = Data(task)
            lock = data.root/"policy_lock.json"
            verify(lock)
            files[lock.as_posix()] = sha(lock)
            fold = data.folds[0]
            ticks = np.asarray(data.blocks[fold]["evaluation"][:COUNT])
            if len(ticks) != COUNT:
                raise ValueError("Short evaluation block")
            score = data.root/fold/"origins.csv.gz"
            files[score.as_posix()] = sha(score)
            panel = pd.read_csv(score)
            for seed in SEEDS:
                folder = data.root/fold/str(seed)
                path = folder/"trace.npz"
                files[path.as_posix()] = sha(path)
                with np.load(path, allow_pickle=False) as archive:
                    trace = dict(archive)
                for arm in ARMS:
                    row = replay(data, ticks, folder, arm, panel[panel.seed == seed],
                                 trace, Path(tmp)/"state.pt")
                    rows.append(row)
                    print(task, seed, arm, row["max_abs"], flush=True)
    sources = {name:sha(name) for name in (
        "check_cross_runtime.py", "cross_runtime.py", "cross_study.py", "cross_heads.py",
        "score_cross.py", "online_runtime.py", "online_policy.py", "gain_heads.py",
        "gain_runtime.py", "cal_runtime.py", "soft_runtime.py", "orthogonal_bands.py")}
    maxima = {k:max(r["max_abs"][k] for r in rows) for k in rows[0]["max_abs"]}
    write(ROOT/"runtime_check.json",dict(status="passed", torch=str(torch.__version__),
          plugin_device="cpu", restore_before_index=96, tolerance_atol_rtol=TOL,
          files=files, sources=sources, rows=rows, max_abs=maxima))
    print(maxima)


if __name__ == "__main__":
    main()
