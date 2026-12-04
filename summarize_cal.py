"""Paired forecast evaluation and additive strength-regret diagnostics for gain-cal-v3."""
import json

import numpy as np
import pandas as pd

from cal_data import ROOT, PLAN
from native import sha, write
from summarize_adaptive import paired_intervals, seed_effects
from train_gain import verify

KEYS = ["fold", "seed", "origin", "arm"]
LOSSES = ["mse", "mae"]
SOURCES = {"cal": "soft", "cal_fixed": "soft_fixed", "cal_ridge": "soft_ridge"}
ARMS = set("base soft soft_fixed soft_ridge soft_local dynamic fixed fixed_no_gate no_gate legacy_fixed4 cal constant pooled bands no_uncertainty no_stability constant_by_expert low_adjust high_adjust cal_fixed cal_ridge".split())


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def load():
    for name in ("training_lock", "calibrator_lock", "policy_lock", "evaluation"):
        verify(ROOT / (name + ".json"))
    panels, groups, costs = [], [], []
    for month in PLAN["months"]:
        folder = ROOT / month
        df = pd.read_csv(folder / "origins.csv.gz")
        windows = read(folder / "windows.json")
        np.testing.assert_array_equal(np.sort(df.origin.unique()), windows["evaluation"])
        if (set(df.fold) != {month} or set(df.arm) != ARMS or set(df.seed) != set(PLAN["seeds"])
                or df.duplicated(KEYS).any() or len(df) != len(windows["evaluation"])*len(ARMS)*len(PLAN["seeds"])):
            raise ValueError("Incomplete or unmatched panel " + month)
        losses = df[["mse", "mae", "no_rain_mse", "no_rain_mae"]]
        if not np.isfinite(losses).all().all() or losses.min().min() < 0:
            raise ValueError("Invalid losses")
        panels.append(df)
        groups.append(pd.read_csv(folder / "groups.csv.gz"))
        for seed in PLAN["seeds"]:
            path = folder / str(seed)
            fit = read(path / "fit.json")["stats"]
            policy = read(path / "selection.json")
            costs.append(dict(fold=month, seed=seed, fit_seconds=fit["seconds"],
                              selection_seconds=policy["seconds"], support=sum(policy["support"][:4])))
    panel = pd.concat(panels, ignore_index=True)
    if panel.groupby("origin").fold.nunique().max() != 1:
        raise ValueError("Repeated origin across months")
    return panel, pd.concat(groups, ignore_index=True), pd.DataFrame(costs)


def aggregate(df, keys):
    g = df.groupby(keys + ["arm"])
    out = g[LOSSES].mean().join(g.origin.nunique().rename("n_origins")).reset_index()
    for ref in ("base", "soft", "soft_ridge"):
        for loss in LOSSES:
            values = out[loss].where(out.arm == ref)
            ref_loss = values.groupby([out[k] for k in keys]).transform("max") if keys else values.max()
            out[ref+"_"+loss+"_gain"] = ref_loss - out[loss]
    return out


def scores(panel):
    pairs = [("cal", a) for a in sorted(ARMS - {"cal"})]
    pairs += [(a, b) for a in ("cal_fixed", "cal_ridge") for b in (SOURCES[a], "base", "soft")]
    pairs += [("soft", "base"), ("soft_ridge", "base"), ("cal_ridge", "cal_fixed")]
    contrasts = [(a, b, m) for a, b in pairs for m in LOSSES]
    tables = {}
    for scope, prefix in (("all", ""), ("no_rain", "no_rain_")):
        df = panel[KEYS + [prefix+m for m in LOSSES]].copy()
        df.columns = KEYS + LOSSES
        vals = {name: aggregate(df, keys) for name, keys in
                [("summary", []), ("by_seed", ["seed"]), ("by_fold", ["fold"]), ("by_fold_seed", ["fold", "seed"])]}
        effects = seed_effects(vals["by_fold_seed"], vals["by_seed"], contrasts)
        ci, runs = paired_intervals(df, contrasts, effects)
        vals.update(paired=ci.drop(columns="primary"), effects=effects)
        for name, part in vals.items():
            tables.setdefault(name, []).append(part.assign(scope=scope))
    return dict({k: pd.concat(v, ignore_index=True) for k, v in tables.items()}, runs=runs)


def decompose(groups, n, summary):
    # Keep each additive contribution on the same full-panel MSE scale.
    keys = ["fold", "seed", "channel", "slot"]
    for arm, src in SOURCES.items():
        x, y = [groups[groups.arm == a].set_index(keys).sort_index() for a in (arm, src)]
        pd.testing.assert_frame_equal(x[["expert", "band", "rank"]], y[["expert", "band", "rank"]])
        np.testing.assert_allclose(x.alpha_before, y.alpha, atol=1e-12)
        np.testing.assert_allclose(x.scale_gain, y.scale_gain, atol=1e-12)
        if (x.alpha > y.alpha + 1e-12).any() or (x.alpha < 0).any():
            raise ValueError("Unexpected amplification")
    z = groups.copy()
    z["frequency"] = np.where(z.band == "low", "low", "high")
    regret = z.scale_gain - z.executed_gain
    if regret.min() < -1e-10:
        raise ValueError("Scale oracle violated")
    z["too_large"] = regret.where(z.alpha > z.oracle_scale, 0.)
    z["too_small"] = regret.where(z.alpha <= z.oracle_scale, 0.)
    z["should_close"] = z.too_large.where(z.oracle_scale == 0, 0.)
    z["harm"] = -z.executed_gain.clip(upper=0)
    z["benefit"] = z.executed_gain.clip(lower=0)
    z["active"] = (z.alpha > 0).astype(int)
    cols = ["executed_gain", "prediction_energy", "scale_gain", "match_gain", "too_large", "too_small",
            "should_close", "harm", "benefit"]
    denom = n * len(PLAN["seeds"]) * z.channel.nunique()
    z[cols] = z[cols].mul(z.n / denom, axis=0)
    def group(by):
        return z.groupby(["arm"]+by)[cols+["active"]].sum().reset_index()
    out = {name: group(by) for name, by in [("regret", []), ("frequency", ["frequency"]), ("band", ["band"]),
                                             ("expert", ["frequency", "expert"]), ("month_contribution", ["fold"]),
                                             ("channel", ["channel"])]}
    g = out["regret"].set_index("arm")
    np.testing.assert_allclose(g.executed_gain, summary.set_index("arm").loc[g.index, "base_mse_gain"], atol=1e-10)
    np.testing.assert_allclose(g.too_large + g.too_small, g.scale_gain - g.executed_gain, atol=1e-10)
    a, b = [z[z.arm == arm].set_index(keys).sort_index() for arm in ("cal", "soft")]
    a = a.copy()
    a["gain_delta"] = a.executed_gain - b.executed_gain
    a["old_overshoot"] = b.too_large
    a["old_energy"] = b.prediction_energy
    a["overshot"] = b.alpha > b.oracle_scale
    rows = []
    for signal in ("uncertainty", "instability", "reversal"):
        s = a[a.alpha_before > 0].copy()
        s["bin_start"] = np.minimum(3, np.floor(4*s[signal])) / 4
        tab = s.groupby(["frequency", "bin_start"]).agg(
            groups=("alpha","size"), old_overshoot_fraction=("overshot","mean"), mean_multiplier=("attenuation","mean"),
            old_energy=("old_energy","sum"), old_overshoot=("old_overshoot","sum"),
            new_overshoot=("too_large","sum"), gain_delta=("gain_delta","sum")).reset_index()
        rows.append(tab.assign(signal=signal))
    out["risk_bins"] = pd.concat(rows, ignore_index=True)
    return out


def main():
    panel, groups, costs = load()
    tables = scores(panel)
    tables["cost"] = costs
    tables.update(decompose(groups, panel.origin.nunique(), tables["summary"].query("scope == 'all'")))
    files = {}
    for name, df in tables.items():
        path = ROOT / (name + ".csv")
        df.to_csv(path, index=False)
        files[path.as_posix()] = sha(path)
    write(ROOT/"summary_lock.json", dict(evaluation=sha(ROOT/"evaluation.json"), source=sha(__file__), files=files))
    print(tables["summary"].query("scope == 'all'")[["arm","mse","mae"]].to_string(index=False))


if __name__ == "__main__":
    main()
