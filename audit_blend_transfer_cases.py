"""Hindsight localization only. Never feeds the forward policies."""
import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from audit_blend_transfer import OUT, U, H, Data, TASKS, observations
from blend_policy import replay
from gain_heads import NAMES
from gain_runtime import read_plans
from k_policy import layout
from native import sha, write
from select_k import gather
from soft_policy import optimum
from blend_data import SEEDS
from train_gain import verify


def groups(data, fold, seed, policies, expected):
    folder = data.root / fold / str(seed)
    w = data.blocks[fold]
    old = read_plans(folder)["plans"]["blend"]
    ticks = np.array(w["evaluation"])
    p, e = observations(data, folder, ticks)
    y = e @ U
    weights = replay(old, ticks, gather(p, old), y)[0]
    cal = np.array(w["p2"] + w["p3"])
    pc, ec = observations(data, folder, cal)
    yc = ec @ U
    for arm, ts in [("blend", old), ("match", policies["match"]), ("recut", policies["recut"])]:
        layout(ts)
        total, i = 0., 0
        for c, t in enumerate(ts):
            for g in t["groups"]:
                l, r = g["cols"][0], g["cols"][-1] + 1
                a = g["action"]
                pred = p[:, c, :, l:r]
                truth = y[:, c, l:r]
                scale = weights[:, i, None] if arm == "blend" else g["alpha"]
                q = pred[:, a] * scale
                norm = H * len(data.channels)
                def dot(x, z):
                    return (x*z).sum(-1).mean(0) / norm
                inner, power = dot(q, truth), dot(q, q)
                gain = 2*inner-power
                total += gain
                dots = dot(pred, truth[:, None, :])
                # How much genuinely positive gain can splitting unlock above switching off?
                # Give each column its own hindsight expert and constant multiplier.
                xy = (pred * truth[:, None, :]).mean(0) / norm
                energy = np.square(pred).mean(0) / norm
                _, individual = optimum(2*xy-energy, energy)
                _, pooled = optimum(2*dots-energy.sum(1), energy.sum(1))
                split = individual.max(0).sum()
                if split + 1e-12 < pooled.max():
                    raise ArithmeticError("Splitting lost an available expert")
                # If dot>0 there exists a sufficiently small positive static multiplier.
                # No favorable dot rules out only nonnegative constant scaling of this library.
                cause = "nonloss"
                if gain < 0:
                    if inner > 0:
                        cause = "oversize"
                    elif dots[a] > 0:
                        cause = "timing"
                    elif dots.max() > 0:
                        cause = "alternate"
                    else:
                        cause = "none_aligned"
                prior = np.nan
                if arm != "blend":
                    z = pc[:, c, a, l:r] * scale
                    prior = dot(z, 2*yc[:, c, l:r]-z)
                yield dict(task=data.task, fold=fold, seed=seed, arm=arm, channel=data.channels[c],
                           first=l, last=r-1, expert=NAMES[a], mean_scale=float(np.mean(scale)),
                           inner=inner, power=power, gain=gain, cal_gain=prior, cause=cause,
                           oracle_group=pooled.max(), oracle_columns=split,
                           no_aligned_columns=int((xy.max(0) <= 0).sum()))
                i += 1
        np.testing.assert_allclose(total, (expected.base - expected[arm]).mean(), atol=1e-10, rtol=0)


def main():
    torch.set_num_threads(1)
    files = {Path(__file__).name: sha(__file__)}
    records, bins = [], []
    for task in TASKS:
        folder = OUT / task
        verify(folder/"lock.json")
        files[(folder/"lock.json").as_posix()] = sha(folder/"lock.json")
        panel = pd.read_csv(folder/"origins.csv.gz")
        if task.startswith("weather"):
            means = panel.groupby(["fold","origin"])[["base","blend","base_mae","blend_mae"]].mean()
            strata = pd.qcut(means.base, [0,.5,.9,.99,1], labels=["0-50","50-90","90-99","99-100"])
            for label, part in means.groupby(strata, observed=True):
                mse, mae = part.base-part.blend, part.base_mae-part.blend_mae
                bins.append(dict(task=task, percentile=label, n=len(part), mse=mse.mean(), mae=mae.mean(),
                                 win_mse=(mse>0).mean(), win_mae=(mae>0).mean()))
        else:
            data = Data(task)
            rules = json.loads(gzip.decompress((folder/"rules.json.gz").read_bytes()))
            for (f, seed), sub in panel.groupby(["fold","seed"]):
                records.extend(groups(data, f, seed, rules[f"{f}/{seed}"]["plans"], sub))
    frame = pd.DataFrame(records)
    harm = frame[(frame.arm == "blend") & (frame.gain < 0)].copy()
    shares = -harm.groupby(["task","fold","cause"]).gain.sum().unstack(fill_value=0) / len(SEEDS)
    for name, table in [("groups.csv.gz",frame), ("harm.csv",shares.reset_index()), ("weather.csv",pd.DataFrame(bins))]:
        path = OUT / name
        table.to_csv(path, index=False, compression=dict(method="gzip",mtime=0) if name.endswith(".gz") else None)
        files[path.as_posix()] = sha(path)
    write(OUT/"cases_lock.json", dict(files=files))


if __name__ == "__main__":
    with threadpool_limits(limits=1, user_api="blas"):
        main()
