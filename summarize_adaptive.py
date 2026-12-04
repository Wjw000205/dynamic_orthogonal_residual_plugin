"""Aggregate the locked Weather panel without treating seeds as extra origins."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from weather_split_stats import moving_block_sum


HORIZON = 96
DRAWS = 2000
RNG_SEED = 318911
LOSSES = ["mse", "mae"]
KEYS = ["fold", "seed", "origin", "arm"]
PRIMARY = [
    ("private", "union"),
    ("private", "shared"),
    ("owner_match", "owner_same"),
    ("adaptive_match", "owner_match"),
    ("adaptive_match", "adaptive_same"),
    ("adaptive_match_gate", "adaptive_match"),
    ("adaptive_match_gate", "adaptive_match_global"),
    ("adaptive_match_gate", "base"),
]
SECONDARY = [
    ("shared", "union"),
    ("atomic", "private"),
    ("adaptive_same", "owner_same"),
    ("adaptive_match_state_gate", "adaptive_match_gate"),
    ("adaptive_match_gate", "flat_mlp"),
    ("adaptive_match_gate", "adaptive_same_gate"),
    ("adaptive_match_gate", "owner_match_gate"),
    ("adaptive_match", "flat_mlp"),
]
MAIN = ["base", "flat_mlp", "union", "shared", "private", "atomic", "owner_same",
        "owner_match", "adaptive_same", "adaptive_match", "adaptive_match_global",
        "adaptive_match_state_gate", "adaptive_match_gate"]


def read_panel(root):
    df = pd.read_csv(root / "origins.csv.gz", usecols=KEYS + LOSSES + ["K", "active_K", "mixed", "state"])
    if df.empty or df[KEYS].isna().any().any() or df.duplicated(KEYS).any():
        raise ValueError("Expected a nonempty panel with unique fold, seed, origin and arm keys")
    if not pd.api.types.is_integer_dtype(df.origin):
        raise ValueError("Expected ten-minute integer grid indices")
    if not np.isfinite(df[LOSSES]).all().all() or (df[LOSSES] < 0).any().any():
        raise ValueError("Expected finite nonnegative losses")
    arms = set(df.arm)
    required = set(MAIN) | {arm for pair in PRIMARY + SECONDARY for arm in pair}
    if required - arms:
        raise ValueError(f"Missing comparisons: {sorted(required - arms)}")
    if (df.groupby("origin").fold.nunique() != 1).any():
        raise ValueError("An origin cannot belong to two months")
    if (df.groupby("origin").size() != len(arms) * df.seed.nunique()).any():
        raise ValueError("Every origin needs all seeds and arms")
    protocol = root / "protocol.json"
    if protocol.exists():
        cfg = json.loads(protocol.read_text(encoding="utf-8"))
        policies = set(cfg["candidates"]) | {"owner_same", "owner_match", "adaptive_same", "adaptive_match"}
        expected = (policies | {p + "_gate" for p in policies}
                    | {"base", "flat_mlp", "adaptive_match_global", "adaptive_match_state_gate"})
        if arms != expected or set(df.seed) != set(cfg["seeds"]):
            raise ValueError("Scored arms or seeds differ from protocol")
    windows = {p.parent.name: p for p in root.glob("*/windows.json")}
    if windows:
        if set(windows) != set(df.fold):
            raise ValueError("Missing or extra scored months")
        for fold, path in windows.items():
            expected = json.loads(path.read_text(encoding="utf-8"))["evaluation"]
            actual = np.sort(df.loc[df.fold == fold, "origin"].unique())
            if not np.array_equal(actual, expected):
                raise ValueError(f"Evaluation origins differ from frozen windows in {fold}")
    base = df.loc[df.arm == "base"].groupby("origin")[LOSSES]
    np.testing.assert_allclose(base.min(), base.max(), atol=3e-6, rtol=2e-5)
    policies = ~df.arm.isin(["base", "flat_mlp"])
    if (df.loc[policies, ["K", "active_K", "mixed", "state"]].isna().any().any()
            or (df.loc[policies].groupby("origin").state.nunique() != 1).any()):
        raise ValueError("Missing assignments or inconsistent frozen routing")
    if not df.mixed.dropna().isin([0, 1, False, True]).all():
        raise ValueError("mixed must be a boolean indicator")
    for k in ["K", "active_K"]:
        if ((df[k].dropna() < 0) | (df[k].dropna() % 1 != 0)).any():
            raise ValueError("Group counts must be nonnegative integers")
    if (df.active_K > df.K).any():
        raise ValueError("Enabled count cannot exceed partition size")
    df["mixed"] = df.mixed.astype(float)
    df["enabled_fraction"] = (df.active_K > 0).astype(float).where(df.active_K.notna())
    return df


def aggregate(df, keys):
    # The complete panel gives each origin the same weight at all four levels.
    grouped = df.groupby(keys + ["arm"])
    out = grouped[LOSSES + ["K", "active_K", "mixed", "enabled_fraction"]].mean()
    out["n_origins"] = grouped.origin.nunique()
    out["n_seeds"] = grouped.seed.nunique()
    out = out.reset_index()
    for ref, label in [("base", "base"), ("flat_mlp", "mlp")]:
        for loss in LOSSES:
            values = out[loss].where(out.arm == ref)
            baseline = (values.groupby([out[k] for k in keys]).transform("max")
                        if keys else values.max())
            out[f"{label}_{loss}_gain"] = baseline - out[loss]
    return out


def comparisons(arms):
    pairs = PRIMARY + SECONDARY + [(a, "base") for a in sorted(arms) if a != "base"]
    pairs.extend((a, a[:-5]) for a in sorted(arms) if a.endswith("_gate") and a[:-5] in arms)
    return [(a, b, m) for a, b in dict.fromkeys(pairs) for m in LOSSES]


def seed_effects(by_fold_seed, by_seed, pairs):
    rows = []
    frames = list(by_fold_seed.groupby(["fold", "seed"]))
    frames.extend((("all", seed), g) for seed, g in by_seed.groupby("seed"))
    for (fold, seed), frame in frames:
        scores = frame.set_index("arm")
        for arm, ref, loss in pairs:
            rows.append(dict(fold=fold, seed=seed, arm=arm, reference=ref, metric=loss,
                             n_origins=scores.at[arm, "n_origins"],
                             reference_minus_arm=scores.at[ref, loss] - scores.at[arm, loss]))
    return pd.DataFrame(rows)


def paired_intervals(df, pairs, effects):
    rng = np.random.default_rng(RNG_SEED)
    rows, runs = [], []
    total = np.zeros(len(pairs))
    eligible = np.zeros_like(total)
    draws = np.zeros((DRAWS, len(pairs)))
    n_all = n_eligible = 0

    def record(fold, n, sums, covered, partial, boot):
        if covered:
            point = partial / covered
            lower, upper = point + np.quantile(boot / covered, [.025, .975], axis=0)
        else:
            point = lower = upper = np.full(len(pairs), np.nan)
        cells = effects[effects.fold != "all"] if fold == "all" else effects[effects.fold == fold]
        wins = cells.assign(win=cells.reference_minus_arm > 0).groupby(
            ["arm", "reference", "metric"]).win.agg(["sum", "size"])
        for i, (arm, ref, loss) in enumerate(pairs):
            positive, count = wins.loc[(arm, ref, loss)]
            rows.append(dict(fold=fold, arm=arm, reference=ref, metric=loss,
                             primary=(arm, ref) in PRIMARY and loss == "mse",
                             n_origins=n, reference_minus_arm=sums[i] / n,
                             lower=lower[i] if n == covered else np.nan,
                             upper=upper[i] if n == covered else np.nan,
                             covered_origins=covered, covered_fraction=covered / n,
                             covered_mean=point[i], covered_lower=lower[i], covered_upper=upper[i],
                             positive_fold_seeds=positive, n_fold_seeds=count, persistent=positive == count))

    for fold, part in df.groupby("fold"):
        mean = part.groupby(["origin", "arm"])[LOSSES].mean().unstack().sort_index()
        origins = mean.index.to_numpy()
        contrast = np.column_stack([mean[loss, ref] - mean[loss, arm] for arm, ref, loss in pairs])
        breaks = np.r_[0, np.flatnonzero(np.diff(origins) != 1) + 1, len(origins)]
        covered = 0
        partial = np.zeros_like(total)
        boot = np.zeros_like(draws)
        for start, end in zip(breaks[:-1], breaks[1:]):
            use = end - start >= 2 * HORIZON
            runs.append(dict(fold=fold, first_origin=origins[start], last_origin=origins[end - 1],
                             n_origins=end - start, bootstrap_eligible=use))
            if use:
                block = contrast[start:end]
                covered += len(block)
                partial += block.sum(axis=0)
                boot += moving_block_sum(block, HORIZON, DRAWS, rng)
        sums = contrast.sum(axis=0)
        record(fold, len(origins), sums, covered, partial, boot)
        total += sums
        eligible += partial
        draws += boot
        n_all += len(origins)
        n_eligible += covered
    record("all", n_all, total, n_eligible, eligible, draws)
    return pd.DataFrame(rows), pd.DataFrame(runs)


def markdown(by_seed, by_fold, paired):
    lines = ["# Weather 滚动评价", "",
             "每个预测起点等权。增益均为参照误差减去候选误差，正值表示候选更好。"
             "主要指标为 MSE，MAE 为辅助指标。表格显示八位小数，正收益按未舍入值判断。", ""]

    def table(header, rows):
        for row in [header, ["---"] * len(header), *rows]:
            lines.append("| " + " | ".join(map(str, row)) + " |")
        lines.append("")

    lines.extend(["## 每个训练种子的主要结果", "",
                  "K 是划分出的组数，启用 K 是通过开关的组数，均按起点取平均。"
                  "混配率记录分配了多种预测器的起点比例。基模和展平 MLP 不参与分组比较。", ""])
    rows = []
    for seed, g in by_seed.groupby("seed"):
        for arm, r in g.set_index("arm").loc[MAIN].iterrows():
            counts = (["—"] * 3 if arm in ("base", "flat_mlp") else
                      [f"{r.K:.3f}", f"{r.active_K:.3f}", f"{r.mixed:.1%}"])
            rows.append([seed, arm, f"{r.mse:.8f}", f"{r.mae:.8f}", f"{r.base_mse_gain:+.8f}", *counts])
    table(["seed", "模型", "MSE", "MAE", "对基模 MSE 增益", "K", "启用 K", "混配率"], rows)

    lines.extend(["## 每月相对冻结基模的 MSE 增益", "", "先对同一起点的各 seed 取均值。", ""])
    monthly = by_fold.pivot(index="arm", columns="fold", values="base_mse_gain").loc[MAIN]
    table(["模型", *monthly.columns], [[a, *(f"{x:+.8f}" for x in row)] for a, row in monthly.iterrows()])

    lines.extend(["## 配对比较", "",
                  f"同一起点先平均各 seed。按月和连续片段分别抽取长度 {HORIZON} 的移动块，"
                  f"使用随机种子 {RNG_SEED} 重采样 {DRAWS} 次，给出中心化的逐项 95% 区间。"
                  f"短于 {2 * HORIZON} 个起点的片段进入全量点估计，单独排除在区间外。"
                  "若覆盖不完整，请用覆盖均值解读区间。"
                  "区间以已训练权重、几何和观察月份为条件，未校正多重比较，也未覆盖重新训练与跨月校准的波动。"
                  "持续改善要求每个月的每个 seed 都严格为正。", ""])
    all_pairs = paired[paired.fold == "all"].set_index(["arm", "reference", "metric"])
    for heading, pairs in [("预登记对照", PRIMARY), ("补充对照", SECONDARY)]:
        lines.extend([f"### {heading}", ""])
        rows = []
        for arm, ref in pairs:
            r = all_pairs.loc[arm, ref, "mse"]
            mae = all_pairs.loc[arm, ref, "mae"].reference_minus_arm
            ci = (f"[{r.covered_lower:+.8f}, {r.covered_upper:+.8f}]" if r.covered_origins else "—")
            point = f"{r.covered_mean:+.8f}" if r.covered_origins else "—"
            rows.append([arm, ref, f"{r.reference_minus_arm:+.8f}", f"{mae:+.8f}", point, ci,
                         f"{r.positive_fold_seeds}/{r.n_fold_seeds}", "是" if r.persistent else "否"])
        table(["候选", "参照", "MSE 增益", "MAE 增益", "覆盖 MSE 增益", "覆盖 MSE 区间",
               "MSE 为正的月与 seed 组合", "持续改善"], rows)
    lines.extend(["### 分块区间覆盖", ""])
    table(["月份", "起点数", "区间覆盖起点数", "覆盖率"],
          [[r.fold, r.n_origins, r.covered_origins, f"{r.covered_fraction:.2%}"]
           for r in paired.drop_duplicates("fold").itertuples()])
    lines.append("完整逐月逐 seed 分数见 `by_fold_seed.csv`，配对差值见 `paired_by_seed.csv`，"
                 "各对照的区间见 `paired.csv`，连续片段边界见 `runs.csv`。")
    return "\n".join(lines) + "\n"


def summarize(root):
    df = read_panel(root)
    outputs = {name: aggregate(df, keys) for name, keys in [
        ("by_fold_seed", ["fold", "seed"]), ("by_seed", ["seed"]), ("by_fold", ["fold"]), ("summary", [])]}
    pairs = comparisons(df.arm.unique())
    effects = seed_effects(outputs["by_fold_seed"], outputs["by_seed"], pairs)
    paired, runs = paired_intervals(df, pairs, effects)
    outputs.update(paired_by_seed=effects, paired=paired, runs=runs)
    for name, frame in outputs.items():
        frame.to_csv(root / (name + ".csv"), index=False)
    report = markdown(outputs["by_seed"], outputs["by_fold"], paired)
    (root / "tables.md").write_text(report, encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("reports_adaptive"))
    summarize(parser.parse_args().root)
