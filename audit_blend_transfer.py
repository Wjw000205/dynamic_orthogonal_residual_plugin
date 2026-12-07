"""Exploratory chronological replay. No expert fitting or deployment changes."""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from blend_data import Data, ROOT, TASKS, SEEDS
from blend_policy import replay
from gain_runtime import read_plans
from k_policy import H, LEFT, RIGHT, layout, partition, sums
from native import sha, write
from orthogonal_bands import cosine_basis
from select_k import gather, observations
from soft_policy import optimum
from train_gain import verify

OUT = ROOT / "geometry_audit" / "transfer"
U = cosine_basis(H).numpy()
INDEX = {(int(l), int(r)): i for i, (l, r) in enumerate(zip(LEFT, RIGHT))}
STATIC = ("scale", "match", "recut")


def fit_static(p, target, old):
    """Nested static fits. Same recent examples, shrinkage domain and expert library."""
    layout(old)
    policies = {arm: [] for arm in STATIC}
    gains = dict.fromkeys(STATIC, 0.)
    moved = 0
    for c, plan in enumerate(old):
        power = np.maximum(0., sums(np.square(p[:, c]).mean(0)))
        cross = sums((p[:, c] * target[:, c, None]).mean(0))
        alpha, gain = optimum(2 * cross - power, power)
        groups = plan["groups"]
        cuts = [0] + [g["cols"][-1] + 1 for g in groups]
        best = partition(gain.max(0), count=len(groups))
        moved += len(set(best) - set(cuts))
        for arm in STATIC:
            edges = best if arm == "recut" else cuts
            out = []
            for j, (l, r) in enumerate(zip(edges, edges[1:])):
                idx = INDEX[l, r]
                a = int(groups[j]["action"] if arm == "scale" else gain[:, idx].argmax())
                gains[arm] += gain[a, idx] / (len(old) * H)
                out.append(dict(cols=list(range(l, r)), action=a, alpha=float(alpha[a, idx])))
            policies[arm].append(dict(groups=out))
    if np.min(np.diff(list(gains.values()))) < -1e-10:
        raise ArithmeticError("Nested calibration fits lost gain")
    return policies, gains, moved


def shrink(deployed, target, owner):
    """One additional multiplier per existing channel/group, only from settled rows."""
    def pool(a):
        return np.bincount(owner.ravel(), weights=a.mean(0).ravel())
    v = pool(deployed ** 2)
    return optimum(2 * pool(deployed * target) - v, v)[0]


def score(d, fold, seed, reference):
    w = d.blocks[fold]
    folder = d.root / fold / str(seed)
    old = read_plans(folder)["plans"]["blend"]
    cal = np.array(w["p2"] + w["p3"], dtype=np.int64)
    ticks = np.array(w["evaluation"], dtype=np.int64)
    if not len(cal) or max(cal) + H > min(ticks) or np.any(np.diff(ticks) <= 0):
        raise ValueError("Bad chronological split")
    p, e = observations(d, folder, cal)
    plans, gains, moved = fit_static(p, e @ U, old)
    del p, e
    p, e = observations(d, folder, ticks)
    y = e @ U
    raw = gather(p, old)
    _, owner = layout(old)
    scale = replay(old, ticks, raw, y)[0]
    q = raw * scale[:, owner]
    cut = ticks[len(ticks) // 2]
    early, late = ticks + H <= cut, ticks >= cut
    if not early.any() or max(ticks[early]) + H > min(ticks[late]):
        raise ValueError("No settled prefix")
    factor = shrink(q[early], y[early], owner)
    rows = pd.DataFrame(dict(task=d.task, fold=fold, seed=seed, origin=ticks, late=late))

    def add(name, corr, sl=slice(None)):
        err = e[sl] - corr @ U.T
        mse = np.square(err).mean((1, 2))
        np.testing.assert_allclose(mse, np.square(y[sl] - corr).mean((1, 2)), rtol=0, atol=1e-10)
        rows.loc[sl, name] = mse
        rows.loc[sl, name + "_mae"] = np.abs(err).mean((1, 2))

    add("base", np.zeros_like(q))
    add("blend", q)
    add("attenuate", q[late] * factor[owner], late)
    for name, ts in plans.items():
        gs, ids = layout(ts)
        add(name, gather(p, ts) * np.asarray([g["alpha"] for g in gs])[ids])
    drift = 0.
    for name in ("base", "blend"):
        ref = reference[(reference.seed == seed) & (reference.arm == name)].sort_values("origin")
        np.testing.assert_array_equal(ticks, ref.origin)
        diff = rows[[name, name + "_mae"]].to_numpy() - ref[["mse", "mae"]].to_numpy()
        np.testing.assert_allclose(diff, 0., atol=1e-9, rtol=0.)
        drift = max(drift, float(np.abs(diff).max()))
    meta = dict(task=d.task, fold=fold, seed=seed, n_cal=len(cal), last_cal_end=int(max(cal)+H),
                start=int(ticks[0]), cut=int(cut), n_early=int(early.sum()), n_late=int(late.sum()),
                last_early_end=int(max(ticks[early])+H), replay_error=drift, moved=moved,
                internal_cuts=len(factor)-len(old), **{"cal_gain_"+a: float(gains[a]) for a in STATIC})
    return rows, meta, dict(plans=plans, factor=factor.tolist())


def run(task):
    d = Data(task)
    dest = OUT / task
    dest.mkdir(exist_ok=True, parents=True)
    files = {Path(__file__).name: sha(__file__)}
    for name in ("training_lock", "policy_lock", "evaluation"):
        path = d.root / (name + ".json")
        verify(path)
        files[path.as_posix()] = sha(path)
    panel, meta, rules = [], [], {}
    for fold in d.folds:
        ref = pd.read_csv(d.root / fold / "origins.csv.gz")
        for seed in SEEDS:
            frame, info, rules[f"{fold}/{seed}"] = score(d, fold, seed, ref)
            panel.append(frame)
            meta.append(info)
        print(task, fold, flush=True)
    pd.concat(panel).to_csv(dest/"origins.csv.gz", index=False,
                            compression=dict(method="gzip", compresslevel=3, mtime=0))
    pd.DataFrame(meta).to_csv(dest/"checks.csv", index=False)
    (dest/"rules.json.gz").write_bytes(gzip.compress(json.dumps(rules, allow_nan=False).encode(), mtime=0))
    for name in ("origins.csv.gz", "checks.csv", "rules.json.gz"):
        path = dest / name
        files[path.as_posix()] = sha(path)
    write(dest/"lock.json", dict(files=files))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tasks", nargs="*")
    args = parser.parse_args()
    torch.set_num_threads(1)
    np.testing.assert_allclose(U.T @ U, np.eye(H), atol=1e-12, rtol=0)
    with threadpool_limits(limits=1, user_api="blas"):
        for task in args.tasks or sorted(TASKS):
            run(task)
