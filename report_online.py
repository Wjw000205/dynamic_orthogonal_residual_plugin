"""Render annual, seed, monthly and robustness tables from locked results."""
from capture_online import ROOT, table, verify, sha, write


def main():
    verify(ROOT/"capture_lock.json")
    lines=["# 2025 年滚动验证明细","",
           "月度参照用前版整月事后最优收益作分母，在线策略可以超过该参照。联合上界加入本轮允许逐起点变化的低频组强度。宽松上界允许完全恢复低频观测残差。三种比例均先汇总收益再相除，区间仅反映数值求解精度。",""]
    def render(header,rows):
        for row in [header,["---"]*len(header),*rows]:
            lines.append("|"+"|".join(map(str,row))+"|")
        lines.append("")
    def scores(frame):
        render(["方案","MSE","MAE","比基模 MSE 降幅","月度参照 %","联合上界 %","宽松上界 %"],
               [(r.arm,f"{r.mse:.8f}",f"{r.mae:.8f}",f"{100*r.base_mse_gain/r.base:.3f}%",
                 f"{r.monthly_pct_min:.3f}–{r.monthly_pct_max:.3f}",
                 f"{r.union_pct_min:.3f}–{r.union_pct_max:.3f}",f"{r.relaxed_pct_min:.3f}")
                for r in frame.sort_values("mse").itertuples()])
    annual=table("capture_summary")
    for scope,title in [("all","全部通道"),("no_rain","剔除 rain (mm) 后")]:
        lines.extend(["## "+title,""])
        scores(annual[annual.scope==scope])
    for seed,part in table("capture_by_seed").query("scope=='all'").groupby("seed"):
        lines.extend([f"## Seed {seed}",""])
        scores(part)
    lines.extend(["## 月均 MSE",""])
    cols=["base","cal","online","cal_ridge","ridge_constant","online_ridge","online_constant"]
    panel=table("by_fold").query("scope=='all'").pivot(index="fold",columns="arm",values="mse")
    render(["月份",*cols],[[f,*[f"{r[k]:.7f}" for k in cols]] for f,r in panel.iterrows()])
    lines.extend(["## 稳定性检查","",
        "正差值表示候选更好。整月区间来自配对重采样。预设判据要求所有 seed 年度改善、超过半数月份改善、每次剔除一个月后均改善。",""])
    st=table("stability").query("scope=='all' and metric=='mse' and arm in ['online','online_ridge','online_constant']")
    render(["候选","对照","MSE 差","胜 seed","胜月","剔除单月最差差值","整月 95% 区间","通过"],
           [(r.arm,r.reference,f"{r.reference_minus_arm:.7f}",r.positive_seeds,r.positive_months,
             f"{r.loo_min:.7f}",f"[{r.month_lower:.7f}, {r.month_upper:.7f}]","是" if r.stable else "否")
            for r in st.itertuples()])
    lines.append("[各月各 seed 的结果和兑现率](capture_by_fold_seed.csv) · [逐 seed](capture_by_seed.csv) · "
                 "[稳定性判定](stability.csv) · [配对区间](paired.csv) · [逐月剔除](leave_one_out.csv)")
    path=ROOT/"tables.md"
    path.write_bytes(("\n".join(lines)+"\n").encode("utf-8"))
    write(ROOT/"tables_lock.json",dict(source=sha(__file__),capture=sha(ROOT/"capture_lock.json"),
          files={path.as_posix():sha(path)}))


if __name__=="__main__":
    main()
