"""Paired post hoc comparisons for audit_split_epochs.py."""
import numpy as np
import pandas as pd

from audit_split_epochs import ARMS, DEST, MODES, OUT, POOL
from oci_study import read
from summarize_adaptive import paired_intervals, seed_effects


def main():
    panel = pd.read_csv(DEST/"epoch_origins.csv.gz")
    if panel.duplicated(["fold","seed","origin","arm"]).any():
        raise ValueError("Duplicate key")
    assert len(panel)==24927*3*len(ARMS)*len(MODES)
    historical = pd.read_csv(OUT/"origins.csv.gz",usecols=panel.columns.tolist())
    refs = historical[historical.arm.isin(["shared","base","union_tcn"])]
    panel = pd.concat([panel,refs],ignore_index=True)
    def stats(keys):
        return panel.groupby(keys+["arm"],as_index=False).agg(
            mse=("mse","mean"),mae=("mae","mean"),n_origins=("origin","nunique"))
    monthly,seed,total = stats(["fold","seed"]),stats(["seed"]),stats([])
    for name,frame in [("by_fold_seed",monthly),("by_seed",seed),("summary",total)]:
        frame.to_csv(DEST/f"epoch_{name}.csv",index=False)
    pairs = [(f"{mode}.{a}",f"bank.{a}") for mode in MODES[1:] for a in ARMS]
    pairs.extend((f"{m}.owner_match",f"{m}.owner_same") for m in MODES)
    pairs.extend((f"{m}.{a}",ref) for m in MODES for a in ["private","owner_match"]
                 for ref in ["shared","base","union_tcn"])
    contrasts = [(a,b,k) for a,b in pairs for k in ["mse","mae"]]
    effects = seed_effects(monthly,seed,contrasts)
    paired,_ = paired_intervals(panel,contrasts,effects)
    effects.to_csv(DEST/"epoch_effects.csv",index=False)
    paired.to_csv(DEST/"epoch_paired.csv",index=False)
    decisions = pd.read_csv(DEST/"epoch_decisions.csv")
    d = decisions.assign(weighted=decisions.select_n*decisions.select_gain)
    sel = d.groupby(["fold","seed","mode","arm"]).weighted.sum().div(256).rename("select_gain").reset_index()
    sel["arm"] = sel["mode"]+"."+sel["arm"]
    hist = sel.groupby("arm").select_gain.mean()
    checks = pd.read_csv(DEST/"epoch_checks.csv")
    audit = read(DEST/"epoch_score_check.json")
    original = d[(d["mode"]=="slot") & d.arm.isin(POOL)].drop_duplicates(["fold","seed","arm","slot"])
    distinct = original.groupby(["fold","seed","arm"]).epoch.nunique()
    out = ["# 独立优化与独立选轮的复核", "",
           "这是在已经观察过的 2021 年 7–12 月 Weather 窗口上开展的事后诊断。"
           "沿用原始两组 owner、固定联合基和路由，不搜索 K，不另加开关。", "",
           "## 独立优化是否改变训练", "",
           "对三个私有候选分别重训。每组各用一个 AdamW，只对本组坐标误差求导，分母均为 NHC。"
           "完整冻结编码器，复用原初始化、批次、学习率、权重衰减及每头 144 次更新。"
           "每个头仍在该月所有训练路由上共享，目标通道共用其参数。"
           "这隔离了私有头之间的优化器与梯度，没有另训每路由编码器。", "",
           f"共 {len(checks)} 次双头拟合。对照原训练，所有选择曲线最大差 {checks.max_select_delta.max():.3g}，"
           f"原选轮次的权重最大差 {checks.max_weight_delta.max():.3g}。"
           f"复算 {audit['n']:,} 条原策略逐起点 MSE 和 MAE，最大差 {audit['max_abs']:.3g}。"
           "原始私有头没有共享可训练参数，损失可加，AdamW 按参数维护状态。"
           "在此训练器中，分开优化不会解除额外的梯度耦合。共同选轮仍可能限制某个头。", "",
           "## 共同选轮与独立选轮", "",
           "每次都只从历史选择周的 256 个起点中选 0–6 轮。bank 复用整套候选的最低选择 MSE 轮次。"
           "slot 对各槽位单独选择、跨路由合并。route_slot 再分路由，选择周未见的路由回退到 slot。"
           "每种选轮方式下，owner_same 按路由选一种网络，owner_match 允许两组分别选不同类型。"
           "未见路由的两者都回退到 private。epoch 0 可让该组输出零。所有决策在复算未来得分前落盘。", "",
           f"逐槽选轮后有 {int((distinct>1).sum())}/{len(distinct)} 套候选的两个头选中不同轮次。"
           "按路由独立选轮增加了历史选择自由度，也可能让估计更加不稳定。", "",
           "各 seed 和总体 MSE 均按起点等权，MAE 为总体值。", "",
           "|方案|2027|2028|2029|MSE|MAE|",
           "|---|---:|---:|---:|---:|---:|"]
    seeds = seed.pivot(index="arm",columns="seed",values="mse")
    for r in total.itertuples():
        values = [*seeds.loc[r.arm],r.mse,r.mae]
        out.append("|"+r.arm+"|"+"|".join(f"{v:.8f}" for v in values)+"|")
    out.extend(["","## 改善是否从选择周延续到下月", "",
                "正值表示候选优于参照。选择周和后续月各自按起点等权。"
                "区间先在相同起点平均三个种子的配对差，再按月和连续段做 96 步移动块重采样 2,000 次。"
                "区间以本次训练、几何和月份为条件，不校正多重比较。正数次数只描述方向一致性。","",
                "|候选|参照|选择周 MSE 改善|下月 MSE 改善|下月 95% 区间|正值月 × seed|",
                "|---|---|---:|---:|---:|---:|"])
    for r in paired[(paired.fold=="all") & (paired.metric=="mse")].itertuples():
        if r.reference not in hist.index:
            continue
        out.append(f"|{r.arm}|{r.reference}|{hist[r.arm]-hist[r.reference]:+.8f}|"
                   f"{r.reference_minus_arm:+.8f}|[{r.lower:+.8f}, {r.upper:+.8f}]|{r.positive_fold_seeds}/18|")
    out.extend(["","## 复算", "",
                "仓库根目录先运行 `python audit_split_epochs.py`，再运行 `python summarize_split_epochs.py`。"
                "前者默认重训并写入本诊断目录。指定 `--score-only` 可从已保存的选择权重复算。",
                "原实验文件保持不变。", "",
                "[训练核对](epoch_checks.csv) · [各槽选择曲线，state=-1 表示全路由](epoch_curves.csv) · "
                "[选择决策](epoch_decisions.csv) · [训练与决策锁](epoch_lock.json) · "
                "[逐月逐 seed](epoch_by_fold_seed.csv) · [配对区间](epoch_paired.csv) · "
                "[逐起点](epoch_origins.csv.gz)"])
    (DEST/"epochs.md").write_text("\n".join(out)+"\n",encoding="utf8")
    print("\n".join(out))


if __name__=="__main__":
    main()
