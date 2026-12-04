"""Render measured results, including retrospective diagnostics of month sensitivity."""
import pandas as pd
import numpy as np

from capture_cal import ROOT, table, verify
from native import sha, write

MAIN=["base","dynamic","fixed","soft","soft_fixed","soft_ridge","cal","cal_fixed","cal_ridge"]


def monthly():
    rows=[]
    for path in sorted(ROOT.glob("2024-*/groups.csv.gz")):
        groups=pd.read_csv(path)
        # Strength of the best single scalar multiplying the old deployed correction.
        for (fold,arm),part in groups[groups.arm.isin(MAIN+["constant"])].groupby(["fold","arm"]):
            for band,sub in [("all",part),("low",part[part.band=="low"]),("high",part[part.band!="low"])]:
                energy=sub.prediction_energy.sum()/63
                gain=sub.executed_gain.sum()/63
                cross=(energy+gain)/2
                scale=np.clip(cross/energy,0,1) if energy else 0.
                rows.append(dict(fold=fold,arm=arm,band=band,energy=energy,gain=gain,
                                 retrospective_common_scale=scale,scale_gain=scale*(2*cross-scale*energy)))
    out=pd.DataFrame(rows)
    actual=table("by_fold").query("scope=='all'")
    check=out.query("band=='all'").merge(actual,on=["fold","arm"],validate="one_to_one")
    np.testing.assert_allclose(check.gain,check.base_mse_gain,atol=1e-10)
    return out


def main():
    verify(ROOT/"capture_lock.json")
    scale=monthly()
    scale.to_csv(ROOT/"monthly_scale.csv",index=False)
    lines=["# 逐 seed、逐月和消融结果","",
           "均为原训练标准化尺度。各起点等权，年度汇总先汇总收益再除以共同连续上界。兑现率两端仅反映数值证书的宽度。正差值表示候选更好。",""]
    def render(header,rows):
        for row in [header,["---"]*len(header),*rows]:
            lines.append("|"+"|".join(map(str,row))+"|")
        lines.append("")
    def results(df):
        render(["方案","MSE","MAE","相对基模 MSE 降幅","兑现率 %"],
            [(r.arm,f"{r.mse:.8f}",f"{r.mae:.8f}",f"{100*r.base_mse_gain/r.base:.3f}%",
              f"{r.capture_pct_min:.3f}–{r.capture_pct_max:.3f}") for r in df.itertuples()])
    full=table("capture_summary")
    for scope,label in [("all","全部 21 通道"),("no_rain","排除 rain (mm) 的敏感性分析")]:
        lines.extend(["## "+label,""])
        results(full[full.scope==scope].sort_values("mse"))
    for seed,df in table("capture_by_seed").query("scope=='all'").groupby("seed"):
        lines.extend([f"## Seed {seed}",""])
        results(df.set_index("arm").loc[MAIN].reset_index())
    lines.extend(["## 按月汇总三个 seed","",
        "最后一列是用当月标签回看，为旧动态方案全部目标、组和 seed 共用一个乘数时的最优值，限制在 [0,1]。只用于诊断。",""])
    m=table("by_fold").query("scope=='all'").pivot(index="fold",columns="arm",values="mse")
    opt=scale.query("arm=='soft' and band=='all'").set_index("fold").retrospective_common_scale
    arms=["base","soft","cal","soft_fixed","cal_fixed","soft_ridge","cal_ridge"]
    render(["月份",*arms,"回看乘数"],[[f,*[f"{r[a]:.6f}" for a in arms],f"{opt[f]:.3f}"] for f,r in m.iterrows()])
    lines.extend(["## 月内配对差值","",
        "以下为全通道主指标。年度差使用全部起点，分块区间仅覆盖足够长的连续段。胜数按月和 seed 统计，36 个格子共享数据。",""])
    ci=table("paired").query("scope=='all' and fold=='all' and metric=='mse'")
    render(["候选","对照","全年差","覆盖段差","覆盖段条件 95% 区间","胜数 / 36"],
           [(r.arm,r.reference,f"{r.reference_minus_arm:.7f}",f"{r.covered_mean:.7f}",
             f"[{r.covered_lower:.7f}, {r.covered_upper:.7f}]",int(r.positive_fold_seeds)) for r in ci.itertuples()])
    lines.extend(["[各月各 seed 全部方案](by_fold_seed.csv) · [各月各 seed 兑现率](capture_by_fold_seed.csv) · "
                  "[同方案前后变化](improvement_by_seed.csv) · [逐月剔除](leave_month_out.csv) · "
                  "[分频回看乘数](monthly_scale.csv) · [全部配对区间](paired.csv)"])
    (ROOT/"tables.md").write_bytes(("\n".join(lines)+"\n").encode("utf-8"))
    files={p.as_posix():sha(p) for p in (ROOT/"monthly_scale.csv",ROOT/"tables.md")}
    write(ROOT/"tables_lock.json",dict(source=sha(__file__),capture=sha(ROOT/"capture_lock.json"),files=files))


if __name__=="__main__":
    main()
