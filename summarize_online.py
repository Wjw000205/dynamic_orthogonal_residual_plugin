"""Matched Weather forecast losses, conditional intervals and calendar sensitivity."""
import numpy as np
import pandas as pd

from native import sha, write
from oci_study import read
from online_data import PLAN, ROOT
from summarize_adaptive import KEYS, LOSSES, paired_intervals, seed_effects
from summarize_cal import aggregate
from train_gain import verify

ARMS = ["base", *PLAN["static"], *PLAN["online"]]
MONTH_DRAWS = 10000
MONTH_SEED = 481065


def load():
    receipt = verify(ROOT/"evaluation.json")
    losses = LOSSES + ["no_rain_"+k for k in LOSSES]
    panels = []
    for fold in PLAN["months"]:
        path = ROOT/fold/"origins.csv.gz"
        if path.as_posix() not in receipt["files"]:
            raise ValueError(f"Evaluation receipt omits {path}")
        df = pd.read_csv(path, usecols=KEYS+losses)
        origins = read(path.parent/"windows.json")["evaluation"]
        if (not origins or set(df.fold) != {fold} or set(df.arm) != set(ARMS)
                or set(df.seed) != set(PLAN["seeds"]) or df.duplicated(KEYS).any()
                or not pd.api.types.is_integer_dtype(df.origin)
                or not np.array_equal(np.sort(df.origin.unique()), origins)
                or len(df) != len(origins)*len(ARMS)*len(PLAN["seeds"])):
            raise ValueError(f"Incomplete or unmatched panel in {fold}")
        if not np.isfinite(df[losses]).all().all() or (df[losses] < 0).any().any():
            raise ValueError(f"Invalid losses in {fold}")
        base = df[df.arm == "base"].groupby("origin")[losses]
        np.testing.assert_allclose(base.min(), base.max(), atol=1e-9, rtol=1e-7)
        panels.append(df)
    panel = pd.concat(panels, ignore_index=True)
    if panel.groupby("origin").fold.nunique().max() != 1:
        raise ValueError("Repeated origin across months")
    return panel


def comparisons():
    pairs = [(a, b) for a in ("online", "online_ridge") for b in ARMS if b != a]
    pairs.extend((a, "base") for a in ARMS if a != "base")
    pairs.extend((a, source) for a, (source, _) in PLAN["online"].items())
    pairs.extend([("cal_ridge", "ridge_constant"), ("cal_ridge", "cal"),
                  ("ridge_constant", "cal"), ("cal", "soft"), ("cal_ridge", "soft_ridge"),
                  ("online_constant", "cal_ridge"), ("online_constant", "online_ridge")])
    return [(a, b, metric) for a, b in dict.fromkeys(pairs) for metric in LOSSES]


def calendar(paired, effects):
    """Resample the same months for all arms, retaining origin weighting within each draw."""
    months = PLAN["months"]
    n = len(months)
    rng = np.random.default_rng(MONTH_SEED)
    counts = rng.multinomial(n, np.full(n, 1./n), size=MONTH_DRAWS)
    omit = np.ones((n, n), dtype=int) - np.eye(n, dtype=int)
    keys = ["arm", "reference", "metric"]
    annual = effects[effects.fold == "all"].groupby(keys)
    stability, leave = [], []
    for key, group in paired.groupby(keys):
        label = dict(zip(keys, key))
        seeds = annual.get_group(key).reference_minus_arm.to_numpy()
        table = group.set_index("fold")
        n_origins = table.loc[months, "n_origins"].to_numpy()
        delta = table.loc[months, "reference_minus_arm"].to_numpy()
        sums = n_origins*delta
        point = float(sums.sum()/n_origins.sum())
        np.testing.assert_allclose([point, seeds.mean()], table.at["all", "reference_minus_arm"],
                                   rtol=1e-10, atol=1e-12)
        kept = omit@n_origins
        loo = (omit@sums)/kept
        for fold, size, gain in zip(months, kept, loo):
            leave.append(dict(**label, omitted_fold=fold, n_origins=size, reference_minus_arm=gain))
        draws = (counts@sums)/(counts@n_origins)
        lo, hi = np.quantile(draws, [.025, .975])
        wins = int((delta > 0).sum())
        stable = bool((seeds > 0).all() and 2*wins > n and (loo > 0).all())
        stability.append(dict(
            **label, reference_minus_arm=point, positive_seeds=int((seeds > 0).sum()), n_seeds=len(seeds),
            positive_months=wins, n_months=n,
            losing_months=" ".join(fold for fold, value in zip(months, delta) if value < 0),
            tied_months=" ".join(fold for fold, value in zip(months, delta) if value == 0),
            loo_min=loo.min(), loo_max=loo.max(), month_lower=lo, month_upper=hi, stable=stable))
    return pd.DataFrame(stability), pd.DataFrame(leave)


def scores(panel):
    pairs = comparisons()
    tables = {}
    for scope, prefix in (("all", ""), ("no_rain", "no_rain_")):
        df = panel[KEYS + [prefix+k for k in LOSSES]].copy()
        df.columns = KEYS + LOSSES
        out = {name: aggregate(df, keys) for name, keys in [
            ("summary", []), ("by_seed", ["seed"]), ("by_fold", ["fold"]),
            ("by_fold_seed", ["fold", "seed"])]}
        effects = seed_effects(out["by_fold_seed"], out["by_seed"], pairs)
        intervals, runs = paired_intervals(df, pairs, effects)
        out["paired"] = intervals.drop(columns="primary")
        out["effects"] = effects
        out["stability"], out["leave_one_out"] = calendar(intervals, effects)
        for name, values in out.items():
            tables.setdefault(name, []).append(values.assign(scope=scope))
    return {**{k: pd.concat(v, ignore_index=True) for k, v in tables.items()}, "runs": runs}


def main():
    tables = scores(load())
    files = {}
    for name, df in tables.items():
        path = ROOT/(name+".csv")
        df.to_csv(path, index=False, lineterminator="\n")
        files[path.as_posix()] = sha(path)
    for name in ("summarize_adaptive.py", "summarize_cal.py", "weather_split_stats.py"):
        files[name] = sha(name)
    for fold in PLAN["months"]:
        path = ROOT/fold/"windows.json"
        files[path.as_posix()] = sha(path)
    files[(ROOT/"protocol.json").as_posix()] = sha(ROOT/"protocol.json")
    write(ROOT/"summary_lock.json", dict(evaluation=sha(ROOT/"evaluation.json"), source=sha(__file__),
                                       files=files))
    print(tables["summary"].query("scope == 'all'")[["arm", "mse", "mae"]].to_string(index=False))


if __name__ == "__main__":
    main()
