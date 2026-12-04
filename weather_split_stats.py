"""Paired summaries for frozen Weather predictors scored on disjoint calendar folds."""
from pathlib import Path

import numpy as np
import pandas as pd


KEYS = ["fold", "seed", "arm", "origin"]
LOSSES = ["base_mse", "base_mae", "anchor_mse", "anchor_mae", "mse", "mae"]
UPDATES = ["energy", "inner", "radial_gain", "tangent_gain"]


def paired_frame(frame, mlp_arm, time_col):
    """Reject unpaired panels. Loss comparisons use the exact same outcomes in every arm."""
    cols = KEYS + LOSSES + UPDATES + ([time_col] if time_col else [])
    df = frame[cols].copy()
    if df.empty or df[KEYS].isna().any().any() or df.duplicated(KEYS).any():
        raise ValueError("need unique, nonempty fold/seed/arm/origin observations")
    if not pd.api.types.is_integer_dtype(df.origin):
        raise ValueError("origin must be an integer grid index")
    if not np.isfinite(df[LOSSES + ["energy", "inner"]]).all().all():
        raise ValueError("expected finite losses and updates")
    if (df[LOSSES + ["energy"]] < 0).any().any():
        raise ValueError("losses and energy must be nonnegative")
    if time_col:
        df[time_col] = pd.to_datetime(df[time_col], errors="raise", utc=True)
        if df[time_col].isna().any() or len(df[["origin", time_col]].drop_duplicates()) != df.origin.nunique():
            raise ValueError("inconsistent timestamps for a shared origin")
    if df[["origin","fold"]].drop_duplicates().origin.duplicated().any():
        raise ValueError("rolling evaluation folds must have disjoint origins")
    n_seeds, n_arms = df.seed.nunique(), df.arm.nunique()
    if mlp_arm not in df.arm.unique() or (df.groupby(["fold","origin"]).size() != n_seeds*n_arms).any():
        raise ValueError("missing matching seed, MLP, or arm for a scored origin")
    for keys, cols in [(["fold","origin"],["base_mse","base_mae"]),
                       (["fold","seed","origin"],["anchor_mse","anchor_mae"])]:
        group = df.groupby(keys)[cols]
        np.testing.assert_allclose(group.min(), group.max(), atol=3e-6, rtol=2e-5)
    ref = df.loc[df.arm==mlp_arm,["fold","seed","origin","mse","mae"]].rename(
        columns={"mse":"mlp_mse","mae":"mlp_mae"})
    df = df.merge(ref, on=["fold","seed","origin"], how="left",validate="many_to_one")
    for name in ("base","anchor","mlp"):
        for loss in ("mse","mae"):
            df[f"{name}_{loss}_gain"] = df[f"{name}_{loss}"] - df[loss]
    np.testing.assert_allclose(df.anchor_mse_gain,2*df.inner-df.energy,atol=5e-6,rtol=3e-5)
    defined = df.radial_gain.notna() & df.tangent_gain.notna()
    if (df.radial_gain.notna() != df.tangent_gain.notna()).any():
        raise ValueError("incomplete radial/tangential gain pair")
    np.testing.assert_allclose(df.loc[defined,"anchor_mse_gain"],
                               (df.radial_gain+df.tangent_gain)[defined],atol=5e-6,rtol=3e-5)
    return df.sort_values(["origin","seed","arm"])


def summarize_effects(frame, fold_cols, persistence_cols):
    gains = [f"{r}_{m}_gain" for r in ("anchor","base","mlp") for m in ("mse","mae")]
    metrics = LOSSES + UPDATES + gains
    grouped = frame.groupby(fold_cols)
    by_fold = grouped[metrics].mean()
    by_fold["n_origins"] = grouped.size()
    totals = frame.groupby(persistence_cols)[metrics].mean()
    totals["n_origins"] = frame.groupby(persistence_cols).size()
    periods = by_fold.reset_index().groupby(persistence_cols)
    totals["folds"] = periods.size()
    for name in ("base","anchor","mlp"):
        period_gains = periods[name+"_mse_gain"]
        totals[name+"_positive_folds"] = period_gains.apply(lambda g:(g>0).sum())
        totals[name+"_worst_fold_gain"] = period_gains.min()
    for direction in ("radial","tangent"):
        totals[direction+"_positive_folds"] = periods[direction+"_gain"].apply(
            lambda g:(g>0).sum() if g.notna().all() else np.nan)
    return by_fold.reset_index(), totals.reset_index()


def moving_block_sum(values, horizon, n_boot, rng):
    """Sum a run's paired contrasts under a moving-block bootstrap without circular wrapping."""
    n, columns = values.shape
    cumsum = np.vstack((np.zeros(columns), np.cumsum(values,axis=0,dtype=np.float64)))
    full, remainder = divmod(n,horizon)
    sums = np.zeros((n_boot,columns))
    for first in range(0,n_boot,128):
        count = min(128,n_boot-first)
        starts = rng.integers(n-horizon+1,size=(count,full))
        draw = (cumsum[starts+horizon]-cumsum[starts]).sum(axis=1)
        if remainder:
            start = rng.integers(n-remainder+1,size=count)
            draw += cumsum[start+remainder]-cumsum[start]
        sums[first:first+count] = draw
    # Remove deterministic edge weighting before forming centered percentile intervals.
    return sums-sums.mean(axis=0)


def paired_intervals(df, horizon, mlp_arm, n_boot, time_col, freq):
    comparisons = []
    for arm in sorted(df.arm.unique()):
        refs = ["base","anchor"]
        if arm != mlp_arm:
            refs.append(mlp_arm)
        if arm == "joint":
            refs.extend(value for value in ("radial","tangent") if value in df.arm.unique())
        for ref in refs:
            if ref != arm:
                comparisons.extend((arm,ref,loss) for loss in ("mse","mae"))
    rows, calendar = [], []
    total_n = covered_n = 0
    total = np.zeros(len(comparisons))
    covered = total.copy()
    all_draws = np.zeros((n_boot,len(comparisons)))
    rng = np.random.default_rng(318911)
    step_ns = pd.to_timedelta(freq).value

    def append(fold,n,sum_values,n_eligible,eligible_sum,draws):
        estimate = sum_values/n
        for i,(arm,ref,metric) in enumerate(comparisons):
            if n_eligible:
                eligible = eligible_sum[i]/n_eligible
                lo,hi = eligible+np.quantile(draws[:,i]/n_eligible,[.025,.975])
            else:
                eligible=lo=hi=np.nan
            rows.append(dict(fold=fold,arm=arm,reference=ref,metric=metric,n_origins=n,
                             reference_minus_arm=estimate[i],lower=lo if n==n_eligible else np.nan,
                             upper=hi if n==n_eligible else np.nan,
                             covered_origins=n_eligible,covered_fraction=n_eligible/n,
                             covered_mean=eligible,covered_lower=lo,covered_upper=hi))

    for fold,group in df.groupby("fold",sort=False):
        # Identical origins and fixed models are paired before doing any resampling.
        mean = group.groupby(["origin","arm"])[["mse","mae","base_mse","base_mae",
                                               "anchor_mse","anchor_mae"]].mean().unstack()
        origins = mean.index.to_numpy()
        effects = np.column_stack([(mean[(f"{ref}_{metric}",arm)] if ref in ("base","anchor")
                                     else mean[(metric,ref)]) - mean[(metric,arm)]
                                    for arm,ref,metric in comparisons])
        gap = np.diff(origins)!=1
        if time_col:
            ts = group.drop_duplicates("origin").set_index("origin").loc[origins,time_col]
            ns = ts.to_numpy(dtype="datetime64[ns]").view("int64")
            gap |= np.diff(ns)!=step_ns
        boundaries = np.r_[0,np.flatnonzero(gap)+1,len(effects)]
        fold_draws = np.zeros_like(all_draws)
        fold_covered = np.zeros_like(total)
        n_eligible = 0
        for left,right in zip(boundaries[:-1],boundaries[1:]):
            length = right-left
            eligible = length>=2*horizon
            calendar.append(dict(fold=fold,first_origin=origins[left],last_origin=origins[right-1],
                                 n_origins=length,bootstrap_eligible=eligible))
            if eligible:
                v = effects[left:right]
                fold_covered += v.sum(axis=0)
                fold_draws += moving_block_sum(v,horizon,n_boot,rng)
                n_eligible += length
        n = len(origins)
        fold_sum = effects.sum(axis=0)
        append(fold,n,fold_sum,n_eligible,fold_covered,fold_draws)
        total_n += n
        covered_n += n_eligible
        total += fold_sum
        covered += fold_covered
        all_draws += fold_draws
    append("all",total_n,total,covered_n,covered,all_draws)
    return pd.DataFrame(rows),pd.DataFrame(calendar)


def summarize(frame, output_dir, *, horizon=96, mlp_arm="mlp_matched", n_boot=2000,
              time_col=None, freq="10min"):
    """Write per-seed/per-period scores and fixed-model paired block intervals."""
    if horizon<1 or n_boot<2:
        raise ValueError("invalid horizon or bootstrap count")
    if time_col is None and "timestamp" in frame.columns:
        time_col="timestamp"
    df = paired_frame(frame,mlp_arm,time_col)
    by_seed_fold,by_seed = summarize_effects(df,["fold","seed","arm"],["seed","arm"])
    numeric = LOSSES+UPDATES+[f"{r}_{m}_gain" for r in ("anchor","base","mlp") for m in ("mse","mae")]
    fixed = df.groupby(["fold","origin","arm"],as_index=False)[numeric].mean()
    by_fold,summary = summarize_effects(fixed,["fold","arm"],["arm"])
    ci,segments = paired_intervals(df,horizon,mlp_arm,n_boot,time_col,freq)
    out = Path(output_dir)
    out.mkdir(parents=True,exist_ok=True)
    tables = dict(by_seed_fold=by_seed_fold,by_seed=by_seed,by_fold=by_fold,
                  summary=summary,paired=ci,segments=segments)
    for name,table in tables.items():
        table.to_csv(out/(name+".csv"),index=False)
    return tables
