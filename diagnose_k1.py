"""Post hoc Weather control. Freeze K=1, choose only the readout on historical select."""
import json

import numpy as np
import pandas as pd

from adaptive_data import OUT, PLAN
from replay_adaptive import Archive
from adaptive_policy import POOLS
from native import sha
from oci_study import read
from select_adaptive import calibration, models, verify
from summarize_adaptive import DRAWS, HORIZON, RNG_SEED, paired_intervals, read_panel, seed_effects


POOL = POOLS["union"]
REFERENCE = "posthoc_k1"
ARMS = ("adaptive_same", "adaptive_match")
KEY = ["fold", "seed", "state"]


def historical_choices():
    """No gate, tuning, training or evaluation outcome is used here."""
    t = Archive()
    rows = []
    for path in sorted(OUT.glob("2021-*/windows.json")):
        fold = path.parent.name
        select = t.indices(fold,"select")
        for seed in PLAN["seeds"]:
            path = OUT / fold / str(seed)
            anchor, nets = models(path, seed, t)
            geo, gains, base = calibration(t, select, anchor, {k: nets[k] for k in POOL})
            state = geo.state.numpy()
            if not (geo.owner.numpy() >= 0).any(axis=1).all():
                raise ValueError("K=1 requires positive joint rank")
            for k in POOL:
                replay = base - gains[k].sum(1).mean()
                expected = read(path / (k + ".json"))["select"]
                if not np.isfinite(replay) or abs(replay - expected) > 2e-6:
                    raise ValueError(f"Selection replay failed for {path}/{k}")
            for s in range(len(t.bank.owner)):
                take = state == s
                scores = {k: float(gains[k][take].sum(1).mean()) for k in POOL} if take.any() else {}
                # Preserve pool order for exact ties, including the unobserved-state fallback.
                expert = max(scores, key=scores.get) if scores else "union"
                rows.append(dict(fold=fold, seed=seed, state=s, expert=expert,
                                 select_n=int(take.sum()), select_gain=scores))
    return pd.DataFrame(rows)


def scored_panel(choices):
    # Take the full one-group prediction of the historical winner; no averaging of models.
    frame = read_panel(OUT)
    ref = frame[frame.arm.isin(POOL)].merge(choices[KEY + ["expert"]], on=KEY,
                                            how="left", validate="many_to_one")
    ref = ref[ref.arm == ref.expert].copy()
    if not ((ref.K == 1) & (ref.active_K == 1)).all():
        raise ValueError("Expected one enabled group")
    counts = ref.groupby(KEY).size().rename("evaluation_n")
    assignments = choices.join(counts, on=KEY)
    assignments["evaluation_n"] = assignments.evaluation_n.fillna(0).astype(int)
    ref["arm"] = REFERENCE
    panel = pd.concat([ref, frame[frame.arm.isin(ARMS)]], ignore_index=True)
    index = ["fold", "seed", "origin"]
    if (panel.groupby(index).size() != len(ARMS) + 1).any():
        raise ValueError("Missing historical expert for a scored state")
    # Any adaptive prediction using the union must agree with this control.
    overlap = panel[(panel.arm != REFERENCE) & (panel.K == 1)].merge(
        ref[index + ["mse", "mae"]], on=index, validate="many_to_one", suffixes=("", "_ref"))
    for m in ("mse", "mae"):
        np.testing.assert_allclose(overlap[m], overlap[m + "_ref"], rtol=1e-8, atol=1e-10)
    return panel, assignments


def summarize(panel):
    comparisons = [(a, REFERENCE, m) for a in ARMS for m in ("mse", "mae")]
    frames = []
    for seed, g in [("all", panel), *panel.groupby("seed")]:
        def scores(keys):
            return g.groupby(keys + ["arm"])[["mse", "mae", "K"]].mean().join(
                g.groupby(keys + ["arm"]).origin.nunique().rename("n_origins")).reset_index()

        effects = seed_effects(scores(["fold", "seed"]), scores(["seed"]), comparisons)
        ci, _ = paired_intervals(g, comparisons, effects)
        means = pd.concat([scores(["fold"]), scores([]).assign(fold="all")]).set_index(["fold", "arm"])
        ci["seed"] = str(seed)
        ci["k1_error"] = [means.at[(r.fold, REFERENCE), r.metric] for r in ci.itertuples()]
        ci["adaptive_error"] = [means.at[(r.fold, r.arm), r.metric] for r in ci.itertuples()]
        ci["adaptive_mean_K"] = [means.at[(r.fold, r.arm), "K"] for r in ci.itertuples()]
        np.testing.assert_allclose(ci.k1_error - ci.adaptive_error, ci.reference_minus_arm, atol=1e-12)
        frames.append(ci.drop(columns="primary"))
    return pd.concat(frames, ignore_index=True)


def report(result, assignments, digest):
    pooled = result[(result.fold == "all") & (result.seed == "all")]
    findings = []
    for r in pooled.itertuples():
        direction = "降低" if r.reference_minus_arm > 0 else "提高" if r.reference_minus_arm < 0 else "未改变"
        interval = ("覆盖不足" if r.covered_origins < r.n_origins else
                    "区间含零" if r.lower <= 0 <= r.upper else "区间不含零")
        findings.append(f"- 相对固定 K=1，{r.arm} 将平均 {r.metric.upper()} {direction} "
                        f"{abs(r.reference_minus_arm):.8f}，{interval}。")
    lines = ["# 固定 K=1，按历史表现选择预测器", "",
             "**事后探索。** 在查看正式结果后补充这个对照，复用已观察月份。"
             "它不能提供独立确认。正式评分和训练权重保持不变。", "",
             *findings, "",
             "每月、每个 seed、每条路由只保留整个联合空间。用历史 select 的平均 MSE 增益"
             "在 union、union_linear、union_tcn 中选一项。并列按此顺序，未见路由回退 union。"
             "核验锁和 select 回放后，直接取已评分的该项预测误差。三种策略均关闭门控。"
             "当自适应策略也选 K=1 时，脚本逐起点核对误差一致。", "",
             "增益为固定 K=1 的误差减去自适应策略的误差，正值支持自适应。"
             "adaptive_same 只放开分组选择，adaptive_match 还允许各组使用不同网络。"
             "后者单独不能区分分组与预测器匹配。每个起点等权。", "",
             "| 月份 | seed | 起点 | K=1 MSE | K=1 MAE | same MSE 增益 | same MAE 增益 | match MSE 增益 | match MAE 增益 |",
             "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for (fold, seed), group in result.groupby(["fold", "seed"]):
        g = group.set_index(["arm", "metric"])
        base = [g.at[(ARMS[0], m), "k1_error"] for m in ("mse", "mae")]
        gain = [g.at[(a, m), "reference_minus_arm"] for a in ARMS for m in ("mse", "mae")]
        lines.append(f"| {fold} | {seed} | {group.n_origins.iloc[0]} | "
                     + " | ".join([f"{x:.8f}" for x in base] + [f"{x:+.8f}" for x in gain]) + " |")
    lines.extend(["", "## 合并月份和 seed 的配对条件区间", "",
                  f"先对同一起点的各 seed 求均值。按月和连续片段分层，移动块长度 {HORIZON}，"
                  f"重采样 {DRAWS} 次，随机种子 {RNG_SEED}。短于 {2 * HORIZON} 个起点的片段只计入"
                  "全量点估计。95% 区间仅针对覆盖部分，条件为现有训练制品、几何与月份，"
                  "未包括重训或跨月校准的不确定性，未作多重比较校正。分月和分 seed 区间见 CSV。", "",
                  "| 策略 | 指标 | 全量增益 | 覆盖增益 | 覆盖 95% 区间 | 覆盖起点 | 正收益月与 seed 组合 |",
                  "| --- | --- | --- | --- | --- | --- | --- |"])
    for r in pooled.itertuples():
        lines.append(f"| {r.arm} | {r.metric} | {r.reference_minus_arm:+.8f} | {r.covered_mean:+.8f} | "
                     f"[{r.covered_lower:+.8f}, {r.covered_upper:+.8f}] | {r.covered_origins}/{r.n_origins} | "
                     f"{r.positive_fold_seeds}/{r.n_fold_seeds} |")
    counts = assignments.groupby("expert").evaluation_n.sum().reindex(POOL, fill_value=0)
    fallback = assignments.loc[assignments.select_n == 0, "evaluation_n"].sum()
    lines.extend(["", "## 历史选择", "",
                  "按起点与 seed 的组合计数，" + "，".join(f"{k} 选中 {n} 次" for k, n in counts.items())
                  + f"，其中未见路由回退 {fallback} 次。不同 seed 共享起点。", "",
                  "单元格依次给出预测器、select 起点数和评价起点数。M、L、T 分别对应 union、"
                  "union_linear、union_tcn。CSV 中每月每 seed 行的 choices 字段保留各候选的 select 增益。", ""])
    states = sorted(assignments.state.unique())
    lines.append("| 月份 | seed | " + " | ".join(f"路由 {s}" for s in states) + " |")
    lines.append("| " + " | ".join(["---"] * (len(states) + 2)) + " |")
    for (fold, seed), group in assignments.groupby(["fold", "seed"]):
        entries = [f"{dict(zip(POOL, 'MLT'))[r.expert]} {r.select_n}/{r.evaluation_n}"
                   for r in group.sort_values("state").itertuples()]
        lines.append(f"| {fold} | {seed} | " + " | ".join(entries) + " |")
    lines.extend(["", f"评价面板 SHA-256 为 `{digest}`。从仓库根目录运行 `python diagnose_k1.py` 可复算。", ""])
    return "\n".join(lines)


def main():
    verify(OUT / "training_lock.json")
    verify(OUT / "policy_lock.json")
    receipt = read(OUT / "evaluation.json")
    digest = sha(OUT / "origins.csv.gz")
    if (sha(OUT / "policy_lock.json") != receipt["policy_lock"]
            or sha("score_adaptive.py") != receipt["code"]
            or digest != receipt["files"]["origins.csv.gz"]):
        raise ValueError("Evaluation identity mismatch")
    panel, assignments = scored_panel(historical_choices())
    result = summarize(panel)
    choices = {(fold, str(seed)): json.dumps(group.drop(columns=["fold", "seed"]).to_dict("records"),
                                            separators=(",", ":"), allow_nan=False)
               for (fold, seed), group in assignments.groupby(["fold", "seed"])}
    result["choices"] = [choices.get((r.fold, r.seed), "") for r in result.itertuples()]
    result.to_csv(OUT / "posthoc_k1.csv", index=False)
    (OUT / "posthoc_k1.md").write_text(report(result, assignments, digest), encoding="utf-8")
    print(result[(result.fold == "all") & (result.seed == "all")].drop(columns="choices").to_string(index=False))


if __name__ == "__main__":
    main()
