"""Paired forward evaluation for the fixed-geometry direction study."""
from pathlib import Path

import numpy as np
import pandas as pd

from blend_data import Data, SEEDS, TASKS
from native import sha, write
from oci_study import read
from summarize_adaptive import DRAWS, HORIZON, RNG_SEED, paired_intervals, seed_effects
from summarize_blend import KEY, LEVELS, LOSS, aggregate, stability, validate
from train_gain import verify


ROOT = Path("reports_direction")
ARMS = ["base", "blend", "blend_only", "guard", "rematch", "full", "full_hf"]
BANDS = ["low", "mid", "high"]
PAIRS = [(a, b, m) for i, a in enumerate(ARMS) for b in ARMS[:i] for m in LOSS]


def check_fold(df, fold, expected):
    """Require the complete shared clock, frozen base and additive band contributions."""
    validate(df, fold, expected, ARMS)
    if not np.isfinite(df[BANDS].to_numpy()).all():
        raise ValueError("Nonfinite component gain")
    base = df.loc[df.arm == "base"]
    np.testing.assert_allclose(base[BANDS], 0., atol=1e-11, rtol=0.)
    by_origin = base.groupby("origin")[LOSS]
    np.testing.assert_allclose(by_origin.max(), by_origin.min(), atol=1e-10, rtol=0.)
    baseline = base.set_index(["origin", "seed"]).mse
    matched = baseline.reindex(pd.MultiIndex.from_frame(df[["origin", "seed"]]))
    np.testing.assert_allclose(matched.to_numpy() - df.mse, df[BANDS].sum(axis=1),
                               atol=1e-9, rtol=1e-9)


def load(task):
    data = Data(task)
    lock = ROOT / task / "evaluation.json"
    record = verify(lock)
    if record.get("task", task) != task:
        raise ValueError("Wrong task evaluation lock")
    known = {Path(p).resolve(): digest for p, digest in record["files"].items()}
    files = {lock.as_posix(): sha(lock)}
    frames = []
    for fold in data.folds:
        path = ROOT / task / fold / "origins.csv.gz"
        if path.resolve() not in known:
            raise ValueError(f"Unbound scores in {path}")
        files[path.as_posix()] = known[path.resolve()]
        frame = pd.read_csv(path, usecols=KEY + LOSS + BANDS)
        check_fold(frame, fold, data.blocks[fold]["evaluation"])
        frames.append(frame)
    panel = pd.concat(frames, ignore_index=True)
    if panel.groupby("origin").fold.nunique().max() != 1:
        raise ValueError("An origin occurs in multiple evaluation periods")
    return panel, files


def summarize(panel):
    tables = {}
    for name, keys in LEVELS:
        index = keys + ["arm"]
        scores = aggregate(panel, keys)
        bands = panel.groupby(index)[BANDS].mean().reset_index()
        tables[name] = scores.merge(bands, on=index, validate="one_to_one")
    effects = seed_effects(tables["by_fold_seed"], tables["by_seed"], PAIRS)
    intervals, runs = paired_intervals(panel, PAIRS, effects)
    stable, leave = stability(effects, intervals, PAIRS)
    tables.update(effects=effects, paired=intervals.drop(columns="primary"), runs=runs,
                  stability=stable, leave_one_out=leave)
    return tables


def markdown(tables):
    lines = [
        "# 固定正交分组的滚动评价", "",
        "主要比较为 full 相对 blend、blend_only 和 base 的 MSE。full_hf 为单独消融，"
        "允许横跨第 32 列的原组在两侧独立决策。", "",
        "所有方案使用同一任务、时段和起点。误差按原标准化尺度计算，越小越好。"
        "收益为对照误差减候选误差，正值表示改善。各起点等权，各训练种子等权。", "",
        "描述性稳定要求每个种子的全期收益均为正，超过半数时段改善，且每次剔除一个时段后仍有正收益。"
        "判定使用未舍入值。配对区间另列，稳定判据本身不保证统计显著。", "",
        f"同起点先平均各种子的损失，再按时段内连续片段进行配对移动块重采样。"
        f"块长 {HORIZON}，重复 {DRAWS} 次，随机种子 {RNG_SEED}。"
        f"短于 {2*HORIZON} 个起点的片段只进入全量点估计。95% 区间对应覆盖部分的均值，"
        "以现有训练权重和分组为条件。未对多重比较校正。已观察时段属于开发评价。", "",
    ]

    def table(headers, rows):
        for row in [headers, ["---"]*len(headers), *rows]:
            lines.append("|" + "|".join(map(str, row)) + "|")
        lines.append("")

    def losses(row):
        return f"{row.mse:.7f} / {row.mae:.7f}"

    for task in tables["summary"].task.unique():
        def part(key):
            t = tables[key]
            return t[t.task == task]

        avg = part("summary").set_index("arm")
        per_seed = part("by_seed").set_index(["arm", "seed"])
        lines.extend([f"## {task}", "", f"共 {int(avg.loc['base','n_origins'])} 个不同起点。"
                      "每格误差按 MSE / MAE 排列。", ""])
        table(["方案", "全期", *SEEDS, "相对基模 MSE 降幅"],
              [[a, losses(avg.loc[a]), *[losses(per_seed.loc[(a, s)]) for s in SEEDS],
                f"{avg.loc[a,'mse_gain_pct']:+.3f}%"] for a in ARMS])
        lines.extend(["### 逐时段 MSE", ""])
        rows = []
        for fold, frame in part("by_fold").groupby("fold"):
            v = frame.set_index("arm")
            rows.append([fold, int(v.n_origins.iloc[0]), *[f"{v.loc[a,'mse']:.7f}" for a in ARMS]])
        table(["时段", "起点数", *ARMS], rows)
        lines.extend(["### 配对收益和稳定性", ""])
        rows = []
        for r in part("stability").itertuples():
            show_hf = r.arm == "full_hf" and r.reference in ("full", "blend", "blend_only", "base")
            if r.arm != "full" and not show_hf and not (r.metric == "mse" and
                                                       (r.arm, r.reference) in (("guard","blend_only"), ("rematch","guard"))):
                continue
            ci = (f"[{r.covered_lower:+.7f}, {r.covered_upper:+.7f}]" if r.covered_origins else "无覆盖")
            rows.append([r.metric.upper(), r.arm, r.reference, f"{r.gain:+.7f}",
                         f"{r.seed_wins}/{r.seeds}", f"{r.fold_wins}/{r.folds}",
                         f"{r.loo_min:+.7f}", f"{100*r.covered_origins/r.n_origins:.2f}%",
                         ci, "是" if r.stable else "否", " ".join(filter(None,[r.losses,r.ties])) or "—"])
        table(["指标", "候选", "对照", "全量收益", "胜种子", "胜时段", "留一最小收益",
               "覆盖率", "覆盖部分 95% 区间", "稳定", "未改善时段"], rows)
        lines.extend(["### 各频段相对基模的 MSE 贡献", "",
                      "三列之和等于总收益。频段按 DCT 列统计，共用边界的组也按实际列贡献分账。", ""])
        table(["方案", "0–7", "8–31", "32–95", "合计"],
              [[a, *[f"{avg.loc[a,k]:+.7f}" for k in BANDS + ["mse_gain"]]] for a in ARMS[1:]])
    lines.append("[逐种子](by_seed.csv) · [逐时段逐种子](by_fold_seed.csv) · "
                 "[配对差值](effects.csv) · [配对区间](paired.csv) · "
                 "[稳定性](stability.csv) · [逐段留一](leave_one_out.csv) · [区间覆盖](runs.csv)")
    return "\n".join(lines) + "\n"


def main():
    protocol = ROOT / "protocol.json"
    cfg = read(protocol)
    for key, expected in (("tasks", TASKS), ("seeds", SEEDS), ("arms", ARMS)):
        if set(cfg[key]) != set(expected):
            raise ValueError(f"Protocol mismatch for {key}")
    files = {p: sha(p) for p in ("summarize_direction.py", "summarize_blend.py", "summarize_adaptive.py",
                                 "weather_split_stats.py", "blend_data.py", "k_data.py", protocol.as_posix())}
    parts = {}
    for task in TASKS:
        panel, inputs = load(task)
        files.update(inputs)
        for name, frame in summarize(panel).items():
            parts.setdefault(name, []).append(frame.assign(task=task))
        print(task, panel.origin.nunique(), "paired origins", flush=True)
        del panel
    tables = {name: pd.concat(frames, ignore_index=True) for name, frames in parts.items()}
    for name, frame in tables.items():
        path = ROOT / (name + ".csv")
        frame.to_csv(path, index=False)
        files[path.as_posix()] = sha(path)
    path = ROOT / "tables.md"
    path.write_bytes(markdown(tables).encode("utf-8"))
    files[path.as_posix()] = sha(path)
    write(ROOT / "summary_lock.json", dict(tasks=list(TASKS), seeds=list(SEEDS), arms=ARMS,
                                          source=sha(__file__), files=files))


if __name__ == "__main__":
    main()
