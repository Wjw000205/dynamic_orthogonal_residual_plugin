"""Render per-seed, month, ablation, stress and ceiling tables from scored outputs."""
import pandas as pd
from soft_data import ROOT

MAIN=["base","dynamic","fixed","fixed_no_gate","no_gate","legacy_fixed4","scale_only","scale_prior",
      "soft_local","same_match_binary","soft_fixed","soft_ridge","soft"]
STRESS=["drop_last_","only_first_","empty_"]


def main():
    lines=["# 2023 年滚动对照与收益兑现","","MSE 和 MAE 在冻结基模的标准化尺度上计算。"
           "全期按有效起点等权，种子在共同起点配对。增益为参照误差减候选误差。",""]
    def table(names,rows):
        for r in [names,["---"]*len(names),*rows]:
            lines.append("|"+"|".join(map(str,r))+"|")
        lines.append("")
    summary=pd.read_csv(ROOT/"summary.csv").set_index("arm")
    seeds=pd.read_csv(ROOT/"by_seed.csv")
    by_seed=seeds.pivot(index="arm",columns="seed",values="mse")
    lines+=["## 各 seed 的 MSE 和全期平均",""]
    table(["方案",*by_seed.columns,"平均 MSE","平均 MAE","去雨量 MSE"],
          [[a,*[f"{x:.7f}" for x in by_seed.loc[a]],*[f"{summary.at[a,k]:.7f}" for k in
            ("mse","mae","no_rain_mse")]] for a in MAIN])
    monthly=pd.read_csv(ROOT/"by_fold.csv")
    n=monthly.query("arm=='base'").set_index("fold").n_origins
    m=monthly.pivot(index="fold",columns="arm",values="mse")
    keys=["base","dynamic","fixed","fixed_no_gate","soft_fixed","soft"]
    lines+=["## 月度 MSE",""]
    table(["月","起点",*keys],[[f,n[f],*[f"{m.at[f,k]:.7f}" for k in keys]] for f in m.index])
    pairs=pd.read_csv(ROOT/"paired.csv").query("fold=='all' and scope=='all' and metric=='mse'")
    lines+=["## 配对增益与不确定性","",
            "每月在连续起点内做长度 96 的移动块重采样，重复 2,000 次。区间仅对应覆盖起点。"
            "少于 192 个连续起点的片段保留在全量均值中，覆盖明细见 runs.csv。"
            "最后一列逐次剔除一个评价月再计算全期增益，不重新训练。",""]
    rows=[]
    for r in pairs.itertuples():
        gain=m[r.reference]-m[r.arm]
        leave=((n*gain).sum()-n*gain)/(n.sum()-n)
        rows.append([r.arm,r.reference,f"{r.reference_minus_arm:+.7f}",f"{r.covered_mean:+.7f}",
                     f"[{r.covered_lower:+.7f}, {r.covered_upper:+.7f}]",
                     f"{r.positive_fold_seeds}/{r.n_fold_seeds}",f"[{leave.min():+.7f}, {leave.max():+.7f}]"])
    table(["候选","参照","增益","覆盖均值","覆盖 95% 区间","月×seed 胜出","留一月范围"],rows)
    lines+=["## 模拟校准缺失","",
            "仅屏蔽当月的历史校准证据。基模、训练集、过往月份证据及未来评分样本均不变。",""]
    table(["保留证据","旧硬门控","新方案不借历史","新方案借历史"],
          [[label,*[f"{summary.at[p+a,'mse']:.8f}" for a in ("dynamic","soft_local","soft")]]
           for label,p in zip(["原始","去掉末段","仅首段","当月全部缺失"],["",*STRESS])])
    cap=pd.read_csv(ROOT/"capture.csv",dtype={"seed":str}).query("scope=='all' and fold=='all' and pool=='soft'")
    lines+=["## 统一使用连续收缩的事后最优收益作分母","",
            "每折上界允许读取整月结果，不能部署。区间宽度表示数值求界精度。"
            "提升以百分点计，相对旧动态方案。",""]
    table(["seed","模型","兑现率","提升（百分点）","旧剩余差距消除率"],
          [[r.seed,r.arm,f"{r.ratio_min:.3%}–{r.ratio_max:.3%}",
            f"[{100*r.change_min:+.3f}, {100*r.change_max:+.3f}]",
            f"[{r.old_gap_closed_min:+.3%}, {r.old_gap_closed_max:+.3%}]"]
           for r in cap.itertuples() if r.seed=="all" or r.arm in ("soft","dynamic","soft_fixed","fixed_no_gate")])
    lines+=["[全部逐月逐 seed](by_fold_seed.csv) · [配对明细](paired.csv) · [两种上界口径](capture.csv)",""]
    (ROOT/"tables.md").write_text("\n".join(lines),encoding="utf8")


if __name__=="__main__":
    main()
