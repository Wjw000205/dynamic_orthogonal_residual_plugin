"""Summarize paired forward diagnostics and the archived grouping x matching contrasts."""
from pathlib import Path

import numpy as np
import pandas as pd

from audit_blend_transfer import OUT, ROOT, TASKS, SEEDS
from native import sha, write
from summarize_adaptive import paired_intervals, seed_effects
from train_gain import verify


def aggregate(frame, keys):
    group = frame.groupby(keys + ["arm"])
    return group[["mse", "mae"]].mean().join(group.origin.nunique().rename("n_origins")).reset_index()


def factorial():
    src = pd.read_csv(ROOT/"targeted"/"by_fold_seed.csv")
    x = src.pivot(index=["task", "fold", "seed"], columns="arm", values="mse")
    x = x[["base", "blend", "blend_only", "fixed_blend", "fixed_only"]].copy()
    x["match_dynamic"] = x.blend - x.blend_only
    x["match_fixed"] = x.fixed_blend - x.fixed_only
    x["group_new"] = x.blend - x.fixed_blend
    x["group_old"] = x.blend_only - x.fixed_only
    x["match_avg"] = (x.match_dynamic + x.match_fixed) / 2
    x["group_avg"] = (x.group_new + x.group_old) / 2
    np.testing.assert_allclose(x.match_avg + x.group_avg, x.blend - x.fixed_only, atol=1e-14)
    return x.join(src[src.arm == "base"].set_index(x.index.names).n_origins).reset_index()


def main():
    files = {}
    tables = {}
    def bind(p):
        files[p.as_posix()] = sha(p)
    def save(name, frame):
        p = OUT / (name + ".csv")
        frame.to_csv(p, index=False)
        bind(p)

    bind(Path(__file__).resolve().relative_to(Path.cwd()))
    bind(Path("summarize_adaptive.py"))
    bind(Path("weather_split_stats.py"))
    verify(ROOT/"targeted"/"summary_lock.json")
    bind(ROOT/"targeted"/"summary_lock.json")
    x = factorial()
    save("factorial_fold_seed", x)
    cols = list(x.columns[3:-1])
    avg = x[cols].mul(x.n_origins, axis=0).groupby(x.task).sum().div(x.groupby("task").n_origins.sum(), axis=0)
    save("factorial", avg.reset_index())
    for task in TASKS:
        folder = OUT / task
        verify(folder/"lock.json")
        bind(folder/"lock.json")
        data = pd.read_csv(folder/"origins.csv.gz")
        check = pd.read_csv(folder/"checks.csv")
        if (check.last_early_end > check.cut).any() or (check.last_cal_end > check.start).any():
            raise ValueError("Unsettled labels")
        if data.duplicated(["fold", "origin", "seed"]).any() or set(data.seed) != set(SEEDS):
            raise ValueError("Invalid seeds or origins")
        if not data.groupby(["fold", "origin"]).size().eq(len(SEEDS)).all():
            raise ValueError("Unpaired rows")
        np.testing.assert_allclose(data[["base", "blend"]].mean(), avg.loc[task, ["base", "blend"]], atol=1e-9, rtol=0)
        for scope, contrasts in [
            ("full", [("scale","blend"), ("match","scale"), ("recut","match"), ("blend","base")]),
            ("late", [("attenuate","blend"), ("attenuate","base"), ("blend","base")])
        ]:
            part = data if scope == "full" else data[data.late]
            frames = [part[["fold","seed","origin"]].assign(arm=a, mse=part[a], mae=part[a+"_mae"])
                      for a in sorted({a for pair in contrasts for a in pair})]
            panel = pd.concat(frames, ignore_index=True)
            if not np.isfinite(panel[["mse", "mae"]]).all().all():
                raise ValueError("Missing paired scores")
            out = {name: aggregate(panel, keys) for name, keys in [
                ("summary", []), ("by_fold", ["fold"]), ("by_seed", ["seed"]), ("by_fold_seed", ["fold","seed"])]}
            pairs = [(a,b,m) for a,b in contrasts for m in ("mse","mae")]
            effects = seed_effects(out["by_fold_seed"], out["by_seed"], pairs)
            intervals, _ = paired_intervals(panel, pairs, effects)
            out["paired"] = intervals.drop(columns="primary")
            for name, frame in out.items():
                tables.setdefault(name, []).append(frame.assign(task=task, scope=scope))
    for name, frames in tables.items():
        save(name, pd.concat(frames, ignore_index=True))
    write(OUT/"summary_lock.json", dict(files=files))


if __name__ == "__main__":
    main()
