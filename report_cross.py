"""Render traceable comparisons on the same origins for each task."""
import pandas as pd
from cross_geometry import ALL
from cross_study import ROOT


def main():
    def get(name):
        return pd.read_csv(ROOT/(name+".csv"))
    lines=["# 各任务、各 seed 与区间诊断","",
           "各任务内所有方案使用相同起点。增益为对照 MSE 减候选 MSE，正值表示候选更好。各频段贡献均以完整 H×C 归一化，可相加。",""]
    def render(header,rows):
        for row in [header,["---"]*len(header),*rows]:
            lines.append("|"+"|".join(map(str,row))+"|")
        lines.append("")
    def select(name):
        frame=get(name)
        return frame[frame.task==task]
    for task in ALL:
        lines.extend(["## "+task,""])
        rows=select("summary")
        def fmt(r):
            pct="—" if pd.isna(r.union_pct_min) else f"{r.union_pct_min:.2f}–{r.union_pct_max:.2f}"
            return [r.arm,f"{r.mse:.7f}",f"{r.mae:.7f}",f"{r.mse_gain_pct:.3f}%",pct]
        scores=[fmt(r) for r in rows.sort_values("mse").itertuples()]
        base=rows.set_index("arm").at["base","mse"]
        for arm in ("cuts","free"):
            row=select(arm+"/summary")
            row=row[row.arm==arm].iloc[0]
            scores.append([arm,f"{row.mse:.7f}",f"{row.mae:.7f}",f"{100*(1-row.mse/base):.3f}%","—"])
        render(["方案","MSE","MAE","相对基模 MSE 降幅","主实验联合上界兑现率 %"],scores)
        lines.extend(["### 逐 seed 的 MSE / MAE",""])
        seed=pd.concat([select("by_seed"),select("cuts/by_seed").query("arm=='cuts'"),
                        select("free/by_seed").query("arm=='free'")])
        render(["方案","2027","2028","2029"],[[a,*[f"{r.mse:.7f} / {r.mae:.7f}" for r in g.sort_values("seed").itertuples()]]
               for a,g in seed.groupby("arm")])
        lines.extend(["### 分组与收益",""])
        render(["频段","平均组数","组数范围","在线混合收益","改善段数","在线限岭收益","改善段数"],[
            [r.band,f"{r.K_mean:.2f}",f"{r.K_min}–{r.K_max}",*[
                x for v in select("band_summary").query("band==@r.band and arm in ['online','online_ridge']").sort_values("arm").itertuples()
                for x in (f"{v.gain:+.8f}",f"{v.positive_folds}/{v.folds}")]]
            for r in select("geometry_summary").set_index("band").loc[["low","8-15","16-31","32-95"]].reset_index().itertuples()])
        lines.extend(["### 配对稳定性",""])
        st=select("stability").query("metric=='mse'")
        comp=[[r.arm,r.reference,f"{r.gain:+.7f}",r.seed_wins,f"{r.fold_wins}/{r.folds}",f"{r.loo_min:+.7f}",
               "是" if r.stable else "否"] for r in st.itertuples()]
        for r in select("cuts/stability").itertuples():
            comp.append(["cuts",r.reference,f"{r.mse_gain:+.7f}",r.seed_wins,f"{r.fold_wins}/{r.folds}",
                         f"{r.loo_min:+.7f}","是" if r.stable else "否"])
        for r in select("free/stability").itertuples():
            comp.append(["free",r.reference,f"{r.gain:+.7f}",r.seed_wins,f"{r.fold_wins}/{r.folds}",
                         f"{r.loo_min:+.7f}","是" if r.stable else "否"])
        render(["候选","对照","MSE 增益","改善 seed","改善时段","剔除单段最差","通过"],comp)
        lines.extend(["### 保留第 8 列分界时的分布","",
                      "分界值表示右侧区间的第一列。各分位数独立统计，未必共同出现在同一次分解中。",""])
        render(["频段","分界序号","原值","中位数","四分位范围","范围","改变占比"],
               [[r.band,r.cut,r.original,r.median,f"{r.q25}–{r.q75}",f"{r.min}–{r.max}",f"{100*r.changed:.1f}%"]
                for r in select("cuts/boundaries_summary").itertuples()])
        lines.extend(["### 放开全部六个分界时的分布",""])
        render(["分界","中位数","四分位范围","范围"],
               [[r.cut,r.median,f"{r.q25}–{r.q75}",f"{r.minimum}–{r.maximum}"]
                for r in select("free/boundaries_summary").itertuples()])
    lines.append("主实验联合上界未纳入补充的固定在线与可变连续区间策略，因此后两类留空。"
                 "另见[逐时段逐 seed](by_fold_seed.csv)、[连续边界逐时段逐 seed](cuts/by_fold_seed.csv)、"
                 "[全自由边界逐时段逐 seed](free/by_fold_seed.csv)、[分频贡献](band_by_fold_seed.csv)、"
                 "[配对区间](paired.csv)和[全自由边界配对区间](free/paired.csv)。")
    (ROOT/"tables.md").write_bytes(("\n".join(lines)+"\n").encode("utf-8"))


if __name__=="__main__":
    main()
