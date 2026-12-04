"""Summarize the route-separated rerun and its matched fallback control."""
import pandas as pd

from audit_split_epochs import DEST, ARMS, OUT
from summarize_adaptive import paired_intervals, seed_effects


def selection_scores(route):
    keys = ["fold","seed","state","slot","arm"]
    old = pd.read_csv(DEST/"epoch_decisions.csv")
    old = old[old["mode"]=="route_slot"][keys+["select_gain"]].rename(columns={"select_gain":"pooled_gain"})
    d = route.merge(old,on=keys,validate="one_to_one")
    d.loc[~d.supported,["select_gain","pooled_gain"]] = 0.
    result = {}
    for mode,col in [("split","select_gain"),("pooled","pooled_gain")]:
        for arm,value in (d[col]*d.select_n).groupby(d.arm).sum().items():
            result[mode+"."+arm] = value/(18*256)
    return result


def main():
    data = pd.read_csv(DEST/"routes_origins.csv.gz")
    costs = pd.read_csv(DEST/"routes_costs.csv")
    decisions = pd.read_csv(DEST/"routes_decisions.csv")
    sel = selection_scores(decisions)
    keys = ["fold","seed","origin"]
    base = data[data.arm=="private"][keys+["state","supported","base_mse","base_mae"]].copy()
    base = base.rename(columns={"base_mse":"mse","base_mae":"mae"})
    base["arm"] = "base"
    prior = pd.read_csv(OUT/"origins.csv.gz",usecols=keys+["mse","mae","arm"])
    refs = prior[prior.arm.isin(["shared","union_tcn"])].merge(base[keys+["state","supported"]],on=keys)
    frames = [base,refs]
    for mode,prefix in [("split",""),("pooled","pooled_")]:
        f = data[keys+["state","supported"]].copy()
        f["arm"] = mode+"."+data.arm
        for metric in ["mse","mae"]:
            f[metric] = data[prefix+metric]
        frames.append(f)
    panel = pd.concat(frames,ignore_index=True)
    def stats(keys):
        return panel.groupby(keys+["arm"],as_index=False).agg(
            n_origins=("origin","nunique"),mse=("mse","mean"),mae=("mae","mean"))
    month,seed,total = stats(["fold","seed"]),stats(["seed"]),stats([])
    for name,frame in [("by_fold_seed",month),("by_seed",seed),("summary",total),
                       ("by_state",stats(["fold","seed","state","supported"]))]:
        frame.to_csv(DEST/f"routes_{name}.csv",index=False)
    pairs = [("split."+a,"pooled."+a) for a in ARMS]
    pairs += [(m+".owner_match",m+".owner_same") for m in ("pooled","split")]
    pairs += [("split.owner_match",r) for r in ("base","shared","union_tcn")]
    contrasts = [(a,b,k) for a,b in pairs for k in ("mse","mae")]
    effects = seed_effects(month,seed,contrasts)
    paired,_ = paired_intervals(panel,contrasts,effects)
    effects.to_csv(DEST/"routes_effects.csv",index=False)
    paired.to_csv(DEST/"routes_paired.csv",index=False)

    # Training counts per route, aggregated over three expert architectures.
    support = costs.groupby(["fold","seed","state"],as_index=False).agg(
        fit_n=("fit_n","first"),select_n=("select_n","first"),supported=("supported","first"),
        steps_per_head=("steps_per_head","first"),trainable_pool=("trained_params","sum"))
    support = support.merge(base.groupby(["fold","seed","state"]).size().rename("future_n").reset_index(),
                            on=["fold","seed","state"],how="left").fillna({"future_n":0})
    support.future_n = support.future_n.astype(int)
    support.to_csv(DEST/"routes_support.csv",index=False)
    assert support.groupby(["fold","state"]).nunique()[["fit_n","select_n","future_n"]].max().max()==1
    steps = support.pivot(index=["fold","state"],columns="seed",values="steps_per_head")
    unique = support[support.seed==2027]
    fitted = costs.query("fit_n>0")
    updated = costs.groupby(["fold","seed"]).trained_params.sum()
    shared_pool = int(fitted.groupby("expert").trained_params.first().sum())
    fallback = int(unique.loc[~unique.supported,"future_n"].sum())
    assert fallback==int((~base.supported).sum()/3)
    count_label = f"{updated.min():,}" if updated.nunique()==1 else f"{updated.min():,}–{updated.max():,}"
    lines = ["# 按路由和子空间分别训练", "",
        "**本轮按路由再拆权重后，三个路由的混配平均误差都高于跨路由训练。** "
        "隔离训练后，混配相对同类在路由 1 有局部正收益，路由 0 出现负收益，"
        "总体 MSE 改善很小，配对区间含零。当前更值得保留跨路由共享。"
        "稀疏路由样本不足是可能原因，尚未分离样本量、批次变化和参数共享各自的影响。","",
        "在已观察的 Weather 2021 年 7–12 月上补做事后诊断。保留原始两组和联合基。"
        "固定角色编码器、路由、训练起点和选择起点，未加入额外开关。", "",
        "## 谁在共享参数", "",
        "- **pooled** 每个槽一个私有头，在所有路由上训练。每条路由、每个槽独立选轮。"
        "权重来自[上一项独立优化复核](epochs.md)。",
        "- **split** 每条路由、每个槽各有独立头、独立 AdamW 状态和独立选择轮次。"
        "同槽跨路由使用相同初始化，后续只见所属路由的样本。每个头仍对目标通道共享。"
        "private、linear_pair 和 tcn_pair 分别固定 MLP、带 tanh 的仿射头和时间卷积。"
        "owner_same 在每条路由内选同一种架构，owner_match 允许两个槽选不同架构。",
        "- 两边均在历史选择周按路由和槽挑选 0–6 轮。0 轮为零头。无训练样本或无选择样本时，"
        f"两边该路由都返回基模，覆盖 {fallback:,}/24,927 个独立评价起点。因而 pooled 与上一项允许回退到全局轮次的结果可能不同。"
        "基模、共享 MLP 和单组 TCN 列仅列原始参照，未施加这个回退规则。","",
        "## 样本和预算", "",
        f"split 实际拟合 {len(fitted)} 套双头候选，共 {2*len(fitted)} 个独立头。"
        f"三个候选的可训练参数合计每月每 seed 为 {count_label}，"
        f"pooled 为 {shared_pool:,}。冻结表示的参数未计入。"
        "保留原先 6 轮和每轮 24 个批次的顺序，每个批次先筛出本路由样本，空批跳过。"
        "每个有效批按筛后 NHC 归一化。各架构合计见到的样本次数不变，单头样本量、批大小和总更新数发生变化。"
        f"split 所有头共执行 {int(2*costs.steps_per_head.sum()):,} 次 AdamW 更新，"
        f"pooled 为 {18*3*2*144:,} 次。比较反映整套拆分策略，包括这些预算差异。", "",
        "下表的训练、选择和评价数均为起点数。每头更新数依次列出三个 seed，批次顺序会改变空批数量。", "",
        "|月份|路由|训练|选择|后续评价|每头更新|",
        "|---|---:|---:|---:|---:|---:|"]
    for r in unique.itertuples():
        counts = "/".join(map(str,steps.loc[(r.fold,r.state)]))
        lines.append(f"|{r.fold}|{r.state}|{r.fit_n}|{r.select_n}|{r.future_n}|{counts}|")
    lines += ["","## 逐 seed 结果","","各起点等权，前三个数值列为 MSE。","",
              "|方案|2027|2028|2029|MSE|MAE|","|---|---:|---:|---:|---:|---:|"]
    pivot = seed.pivot(index="arm",columns="seed",values="mse")
    for r in total.itertuples():
        values = [*pivot.loc[r.arm],r.mse,r.mae]
        lines.append("|"+r.arm+"|"+"|".join(f"{v:.8f}" for v in values)+"|")
    lines += ["","## 配对比较","",
              "正值表示候选误差更低。选择周和下月各自按起点等权。区间在同一起点平均种子差，"
              "按月和连续段做 96 步移动块重采样 2,000 次。仅覆盖当前制品与月份的条件波动，未做多重校正。"
              "18 个组合的正值次数描述方向一致性。","",
              "|候选|参照|选择周 MSE 改善|下月 MSE 改善|下月 95% 区间|正值月 × seed|",
              "|---|---|---:|---:|---:|---:|"]
    for r in paired[(paired.fold=="all") & (paired.metric=="mse")].itertuples():
        hist = f"{sel[r.arm]-sel[r.reference]:+.8f}" if r.reference in sel else "—"
        lines.append(f"|{r.arm}|{r.reference}|{hist}|{r.reference_minus_arm:+.8f}|"
                     f"[{r.lower:+.8f}, {r.upper:+.8f}]|{r.positive_fold_seeds}/18|")
    lines += ["", "## 异构收益按路由分解", "",
              "以下按评价起点在同一路由内平均。右两列分别比较隔离权重的混配与同类、"
              "隔离权重的混配与跨路由训练的混配。正值均表示隔离权重的混配误差更低。", "",
              "|路由|独立评价起点|其中回零|混配相对同类 MSE 改善|隔离相对跨路由共享 MSE 改善|",
              "|---|---:|---:|---:|---:|"]
    route_means = panel.groupby(["state","arm"]).mse.mean().unstack()
    for state,r in route_means.iterrows():
        support_rows = unique[unique.state==state]
        n = support_rows.future_n.sum()
        off = support_rows.loc[~support_rows.supported,"future_n"].sum()
        lines.append(f"|{state}|{n}|{off}|{r['split.owner_same']-r['split.owner_match']:+.8f}|"
                     f"{r['pooled.owner_match']-r['split.owner_match']:+.8f}|")
    lines += ["","## 复算","",
              "在仓库根目录先完成独立选轮复核，再运行 `python audit_split_routes.py` 和 "
              "`python summarize_split_routes.py`。前者默认重训并保存选择权重，指定 "
              "`--score-only` 可直接回放。未支持路由的空白选择收益表示未选。","",
              "[训练成本](routes_costs.csv) · [样本支持](routes_support.csv) · [选择曲线](routes_curves.csv) · "
              "[决策](routes_decisions.csv) · [权重和选择锁](routes_lock.json) · "
              "[逐月逐 seed](routes_by_fold_seed.csv) · [逐路由](routes_by_state.csv) · "
              "[配对区间](routes_paired.csv) · [逐起点](routes_origins.csv.gz)"]
    (DEST/"routes.md").write_text("\n".join(lines)+"\n",encoding="utf8")
    print("\n".join(lines))


if __name__=="__main__":
    main()
