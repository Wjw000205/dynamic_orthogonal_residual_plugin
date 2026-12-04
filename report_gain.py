"""Generate auditable comparisons. No forecast or policy is selected here."""
import numpy as np
import pandas as pd

from gain_data import ROOT

MAIN=["base","legacy_fixed4","legacy_tcn","fixed","diagonal","dynamic","low_only","ridge_only","no_gate","fixed_no_gate"]


def main():
    out=["# 逐月和逐 seed 对照","",
         "全期按有效起点等权。增益为参照误差减候选误差，正值表示候选误差更低。"
         "岭回归不含训练随机性，三行对应相同预测。",""]
    def table(header,rows):
        for row in [header,["---"]*len(header),*rows]:
            out.append("|"+"|".join(map(str,row))+"|")
        out.append("")
    s=pd.read_csv(ROOT/"by_seed.csv")
    out.extend(["## 每个 seed 的全期结果",""])
    table(["seed","方案","MSE","MAE","相对基模 MSE 增益","相对旧四组 MSE 增益"],
          [[r.seed,r.arm,f"{r.mse:.8f}",f"{r.mae:.8f}",f"{r.base_mse_gain:+.8f}",f"{r.legacy_fixed4_mse_gain:+.8f}"]
           for r in s[s.arm.isin(MAIN)].itertuples()])
    m=pd.read_csv(ROOT/"by_fold.csv")
    scores=m.pivot(index="fold",columns="arm",values="mse")
    n=m[m.arm=="base"].set_index("fold").n_origins
    cols=["base","legacy_fixed4","fixed","dynamic","no_gate","fixed_no_gate"]
    out.extend(["## 月度 MSE",""])
    table(["月份","起点",*cols],[[f,n[f],*[f"{scores.loc[f,c]:.7f}" for c in cols]] for f in scores.index])
    out.extend(["## 主模型相对不同参照的配对差","",
                "区间只对应可分块片段。短片段仍进入全量点估计。逐一剔除一个月后重新加权，"
                "仅检查均值对月份的敏感性，不据此挑选策略。",""])
    a=pd.read_csv(ROOT/"paired.csv").query("fold=='all' and scope=='all' and arm=='dynamic' and metric=='mse'")
    rows=[]
    for r in a.itertuples():
        gain=scores[r.reference]-scores.dynamic
        leave=((gain*n).sum()-gain*n)/(n.sum()-n)
        rows.append([r.reference,f"{r.reference_minus_arm:+.7f}",f"{r.covered_mean:+.7f}",
                     f"[{r.covered_lower:+.7f}, {r.covered_upper:+.7f}]",f"{r.positive_fold_seeds}/36",
                     f"[{leave.min():+.7f}, {leave.max():+.7f}]"])
    table(["参照","全量增益","覆盖增益","覆盖 95% 区间","胜出次数","留一月增益范围"],rows)
    out.extend(["## 同一候选池的事后收益兑现","",
                "分母为允许知道评价月标签时，相对基模可获得的误差下降。区间端点对应数值上下界，"
                "不表示跨时段抽样误差。不同池的分母不同。",""])
    cap=pd.read_csv(ROOT/"capture.csv",dtype={"seed":str}).query("fold=='all' and seed=='all' and scope=='all'")
    table(["候选池","方案","实际增益","最优增益范围","兑现比例"],
          [[r.pool,r.arm,f"{r.gain:.8f}",f"[{r.possible_gain_min:.8f}, {r.possible_gain_max:.8f}]",
            f"{r.realized_min:.3%}–{r.realized_max:.3%}"] for r in cap.itertuples()])
    out.extend(["[逐月逐 seed 全部指标](by_fold_seed.csv) · [去雨量和配对区间](paired.csv) · "
                "[逐月兑现率](capture.csv) · [连续段覆盖](runs.csv)",""])
    (ROOT/"tables.md").write_text("\n".join(out),encoding="utf8")


if __name__=="__main__":
    main()
