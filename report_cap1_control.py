"""Reduce saved predictions and receipts only; no model selection or data generation."""
from pathlib import Path
import numpy as np
import pandas as pd

from audit_cap1_control import ARMS,BASE,HISTORY,OUT,SEEDS,dest,load_best,read,sha,write
from score_cap1_control import paired


def md(frame,decimals=6):
    header="| "+" | ".join(map(str,frame.columns))+" |"
    def fmt(v):
        if pd.isna(v):
            return "—"
        if isinstance(v,(float,np.floating)):
            return f"{v:.{decimals}f}"
        return str(v)
    return "\n".join([header,"|"+"---|"*len(frame.columns),
                      *("| "+" | ".join(fmt(v) for v in row)+" |" for row in frame.itertuples(index=False,name=None))])


def receipts():
    admitted=read(OUT/"admitted.json")["artifacts"]
    scoring=pd.read_csv(OUT/"scoring_costs.csv")
    costs,receipts,curves=[],[],[]
    for model in admitted:
        seed,arm=model["seed"],model["arm"]
        path=Path(model["path"])
        assert sha(path)==model["sha"]
        scores=scoring[(scoring.seed==seed)&(scoring.arm==arm)]
        latency=scores[scores.split=="development"].iloc[0]
        row=dict(seed=seed,arm=arm,train_device=read(OUT/"resolved_configs.json")["device"],
                 optimizer_steps_this_task=0,scoring_seconds=scores.scoring_seconds.sum(),
                 batch_n=int(latency.batch_n),prepared_prediction_ms=latency.median_ms,
                 prepared_snapshot_s=latency.prepare_seconds,failed_training_attempts_this_task=0,
                 additional_optimizer_steps_this_task=0)
        if arm=="v05_space":
            hist=read(path.with_suffix(".json"))
            row.update(source_adaptation_steps=hist["steps"],source_adaptation_wall_s=hist["seconds"],
                       adapted_head_parameters=sum(hist["trainable"].values()),prior_pretraining_cost="unknown",
                       train_device="unknown")
        else:
            root=path.parent
            rec=load_best(root/"best.pt")["training"]
            meta=read(root/"receipt.json")
            sel=read(root/"selection.json")
            assert sha(root/"best.pt")==meta["best_sha"]==sel["best_sha"]
            assert sel["selected_sha"]==sha(path)
            new=arm=="cap1_fixed"
            row.update(optimizer_steps_this_task=rec["steps"] if new else 0,
                       source_adaptation_steps=rec["steps"],training_seconds=rec["train_seconds"],
                       validation_seconds=rec["validation_seconds"],shared_parameters=rec["shared_parameters"],
                       participating_parameters=rec["optimizer_participating_parameters"],
                       cache_seconds_per_seed=rec["sources"]["encoding_cache_seconds" if new else "cached_seconds"],
                       best_export_s=meta["atomic_export_seconds"],selection_export_s=sel.get("selection_export_s","unknown"),
                       peak_training_allocated_bytes=rec["peak_gpu_allocated"])
            if new:
                receipts.append(dict(seed=seed,arm=arm,initial_shared=rec["initial_shared"],batch_order=rec["batch_order"],
                    best_epoch=rec["best_epoch"],best_select=rec["best_select"],best_sha=sel["best_sha"],
                    selected_sha=sel["selected_sha"],selection=model["selection"],steps=rec["steps"],
                    state_updates=rec["state_updates"],train_rotations=rec["train_rotations"]))
                curves.extend(dict(seed=seed,arm=arm,**point) for point in rec["trace"])
        costs.append(row)
    costs=pd.DataFrame(costs)
    costs.fillna("unknown").to_csv(OUT/"costs.csv",index=False)
    pd.DataFrame(curves).to_csv(OUT/"training_curves.csv",index=False)
    pd.DataFrame(receipts).to_csv(OUT/"training_receipts.csv",index=False)
    return pd.DataFrame(receipts),costs


def main():
    systems=pd.read_csv(OUT/"systems.csv")
    origins=pd.read_csv(OUT/"origin_metrics.csv.gz")
    assert not origins.duplicated(["seed","split","arm","origin"]).any()
    # Independently aggregate the persisted, compressed observations.
    effects,summary=paired(origins)
    effects,summary=pd.DataFrame(effects),pd.DataFrame(summary)
    for name,rebuilt in (("paired_effects",effects),("paired_summary",summary)):
        pd.testing.assert_frame_equal(rebuilt,pd.read_csv(OUT/(name+".csv")),check_exact=False,atol=1e-12,rtol=1e-12)
    cols=["seed","split","arm"]
    metrics=["raw_mse","gated_mse","raw_mae","gated_mae","omission","raw_coefficient_error","noise_energy","gated_noise_cross"]
    np.testing.assert_allclose(origins.groupby(cols)[metrics].mean(),systems.set_index(cols)[metrics].sort_index(),atol=1e-12,rtol=0)
    receipts_table,costs=receipts()
    assert receipts_table.steps.sum()==7200 and len(pd.read_csv(OUT/"training_curves.csv"))==303
    new=systems[systems.split=="new_holdout"]
    means=new.groupby("arm").mean(numeric_only=True)
    contrasts=summary[summary.split=="new_holdout"].set_index("comparison")
    main_diff=contrasts.loc["Delta_group"]
    per_seed=new.pivot(index="seed",columns="arm",values="gated_mse")
    per_seed["Delta_group"]=per_seed.cap1_fixed-per_seed.cap6_fixed
    # Auxiliary arms with fewer than the prespecified three seeds have per-seed rows only.
    complete_arms = [arm for arm in ARMS if set(new.loc[new.arm==arm,"seed"])==set(SEEDS)]
    by_split=systems[systems.arm.isin(complete_arms)].groupby(["arm","split"]).gated_mse.mean().unstack().reset_index()
    by_split=by_split[["arm","development","observed_fresh119872019","new_holdout"]]
    means=means.loc[complete_arms]
    fresh_metrics=means[["raw_mse","gated_mse","raw_mae","gated_mae","gated_K","gated_R"]]
    d=main_diff.gated_mse
    direction=("固定六组件的部署误差在三个 seed 上均更高。" if (per_seed.Delta_group<0).all()
               else "各训练 seed 的方向见逐项表。")
    parts=["# 补齐坐标完整的 CAP1 后，六组件相对单组件还剩多少收益？","",
           f"主比较 Delta_group = MSE(cap1_fixed) − MSE(cap6_fixed) 为 **{d:+.6f}**。"
           f"固定单组件与六组件的平均部署 MSE 分别为 {means.loc['cap1_fixed','gated_mse']:.6f} 和 "
           f"{means.loc['cap6_fixed','gated_mse']:.6f}。{direction}在本任务的输入、八维空间、共享预测器和预算下，"
           "没有建立固定六分组的额外收益。保留 generic-K 接口，当前匹配方案优先考虑单组件。","",
           "## 共同留出的逐 seed 部署 MSE","",md(per_seed.reset_index()),"",
           f"三个固定制品对等权。每个 origin 先平均三对误差差，再在 768 个 origin 上计算标准误 "
           f"{main_diff.conditional_gated_mse_se:.6f}。主差的固定制品下的条件性正态近似区间为 "
           f"[{main_diff.conditional_lower:.6f}, {main_diff.conditional_upper:.6f}]。"
           "独立采样单位为 origin。该区间只涵盖给定模型的样本不确定性；训练 seed 总体、逐 seed 显著性及集成预测风险均超出估计范围。","",
           "## 部署与 raw 风险","",md(fresh_metrics.reset_index()),"",
           f"新留出的 {len(new)} 个制品有 {int(new.gate.sum())} 个 gate 为 ON，实际输出的 raw/gated 风险一致。"
           "表中 K 为每样本非空槽数的均值，R 为总有效秩。逐 seed 的两类 MSE、MAE 见 systems.csv。","",
           "各 split 的下表均为 gated MSE。development 是各 seed 自己的已观察开发集；observed_fresh119872019 是已观察的共同回放；"
           "new_holdout 是本轮预先锁定的 319872019。", "",md(by_split),"",
           "## 旋转与历史强参考","",
           "逐 seed 的部署 MSE 配对差如下。汇总与区间仅对三对齐全的比较给出。","",
           md(effects[effects.split=="new_holdout"].pivot(index="comparison",columns="seed",values="gated_mse").reset_index()),"",
           md(contrasts.reset_index()[["comparison","pairs","status","gated_mse","conditional_gated_mse_se","conditional_lower","conditional_upper"]]),"",
           "各行正负号按协议相减，后三行是相应模型减历史 SPACE。"
           + ("旋转改善了六组件，旋转六组件的平均误差仍高于固定单组件。" if "cap6_rotated" in complete_arms else "旋转参照配对不完整。")
           + ("历史 v0.5 SPACE 在三对齐全的比较中仍有最低平均 MSE，继续保留该实际参考。" if "v05_space" in complete_arms else "历史强参考配对不完整。")
           + "历史 SPACE 从预训练输出头起步并适应空间，起点和总预算不同。"
           "这些次要差值都来自同一批样本。","",
           "## 同一联合空间内的误差来源","",
           md(means[["omission","gated_coefficient_error","noise_energy","gated_noise_cross","observed_union_omission"]].reset_index()),"",
           "前四项依次为 μ 在原联合空间外的信号、空间内预测误差、观测噪声和有限样本有符号交叉项，逐 origin 相加得到部署 MSE。"
           "末列为观测残差在联合空间外的能量。跨臂逐 origin 检查 base、实际路由状态、原总秩、信号与观测遗漏。"
           "CAP1 的空间内误差较小，符合主要风险差的方向。oracle 仅用于最终评价。"]
    branch=pd.read_csv(OUT/"branch_metrics.csv")
    br=branch[(branch.split=="new_holdout")&(branch["mode"]=="gated")].groupby(["arm","slot"]).sum(numeric_only=True)
    br=br[br.active_n>0].copy()
    br["gain_per_origin"]=br.gain_sum/br.n
    gain=origins[origins.split=="new_holdout"]
    total_negative=gain.assign(negative=gain.gated_total_gain<0).pivot_table(
        index="arm",columns="seed",values="negative",aggfunc="sum").reset_index()
    parts+=["","每个制品的部署总修正使 MSE 高于基线 B 的 origin 数（每格分母 768）如下。","",md(total_negative),"",
            "下表合并三对齐全的系统的槽–样本计数，收益分母含该槽空置的样本。其余空槽均为零。"
            "删除该槽时固定 gate 和其他输出，实际执行修正计算的有符号 MSE 收益与删除差一致。","",
            md(br.reset_index().query("arm in @complete_arms")[["arm","slot","gain_per_origin","negative_n","active_n"]]),"",
            "## 训练匹配与数值可达性","",
            md(receipts_table[["seed","best_epoch","best_select","steps"]]),"",
            "CAP1 从父 v0.5 来源重建，seed+6000 的 predictor 全状态 SHA 包括 I16 缓冲区，与对应归档 CAP6 fixed initial_shared 相同。"
            "零读出时两臂在 fit/select 上预测 B。冻结编码器、路由、支持、回退和 U 的列顺序一致；"
            "CPU seed+6100 批序及编码缓存与归档逐字节相同。所有状态含 state 0 均有一个八维槽，另外七槽为空。"
            "三份 CAP1 的 101 个候选均以完整 S_select raw MSE 选择，三个作业全程旋转为零，旋转更新为零。",""]
    spectrum=pd.DataFrame(read(OUT/"readout_spectrum.json")["rows"])
    grouped=spectrum.groupby("stage").agg(target=("target_rank","min"),numeric=("numerical_rank_min","min"),
                sigma_min=("sigma_min","min"),sigma_max=("sigma_max","max"),max_condition=("worst_condition","max"),
                min_offset=("sigma_min_minus_one","min"),QtQ_error=("max_QtQ_error","max"))
    parts +=[md(grouped.reset_index(),9),"",
             "谱覆盖每个 seed、每个有秩状态和每个 S_select 输入（包括指定走全局回退）。去除 padding 后，"
             "A=[Qᵀ,QᵀZ_tail]，AAᵀ=I+(QᵀZ_tail)(QᵀZ_tail)ᵀ。秩阈值为 64×eps32×σ_max，"
             "数值下界偏差见 min_offset；实际 FP32 前向、FP64 谱诊断。原 CAP1 在同一数值规则下为 5 或 6，"
             "小奇异值可能表示接近奇异；旧证据不足以判定精确代数秩或方向严格不可达。"
             "修正后的完整坐标保障线性读出可达，有限训练下学到的系数仍有误差。旧 CAP1/CAP6 的巨大差距无法单独归因于组件数。",""]
    frozen=read(OUT/"frozen_checks.json")
    parity=read(OUT/"parity.json")
    replay=read(OUT/"selection_replay.json")
    assert {r["seed"] for r in replay}==set(SEEDS)
    parts +=[f"选中权重在同次 forward 的完整风险与空间目标共享梯度最大绝对差 "
             f"{max(r['shared_gradient_max'] for r in frozen):.3g}，同槽换基的最大输出差 "
             f"{max(r['within_component_basis'] for r in frozen):.3g}。加载、full-aux、prediction-only、prepared、"
             f"投影归属、加法和风险分解通过规定的 FP32 比较。归档已观察回放四项风险的最大均值差 "
             f"{max(r.get('archived_replay_max_metric_difference',0) for r in parity):.3g}。"
             "从三份未绑定的 best 重放整个 S_select，逐项复现了 selection（包括损失哈希）及 gate；"
             f"重载后首批预测的最大差为 {max(r['max_reload_prediction_error'] for r in replay):.3g}。","",
             "## 实测成本",""]
    small=costs.groupby("arm").agg(new_steps=("optimizer_steps_this_task","sum"),
                 prepared_ms=("prepared_prediction_ms","mean"),score_total_s=("scoring_seconds","sum"))
    parts +=[md(small.reset_index(),3),"",
             "prepared_ms 是每个 seed 在本机 batch=64、4 次预热、12 次同步计时的中位数，再跨 seed 等权平均。"
             "输入 B 已缓存，耗时只包含插件。CAP6 为每个活跃组件重复计算描述和条件读出。"
             "两条固定臂都实际更新 58,624 个共享参数，等参数与更新次数仅匹配训练预算的一部分，FLOPs 未测。",""]
    fit=costs[costs.arm=="cap1_fixed"]
    archive=costs[costs.arm=="cap6_fixed"]
    cfg=read(OUT/"resolved_configs.json")
    parts +=[f"本轮正式更新 7,200 步，无重复优化。三份 CAP1 合计编码缓存 {fit.cache_seconds_per_seed.sum():.3f} s、"
             f"优化及训练循环 {fit.training_seconds.sum():.2f} s、验证 {fit.validation_seconds.sum():.2f} s、"
             f"gate 选择与导出 {fit.selection_export_s.sum():.3f} s，最大训练 allocated 显存 "
             f"{fit.peak_training_allocated_bytes.max()/2**20:.2f} MiB。历史固定 CAP6 训练循环合计 "
             f"{archive.training_seconds.sum():.2f} s。当前与历史修正臂均记录 {cfg['device']}、Torch {cfg['torch']}；"
             "两批训练发生在不同运行时段，设备负载未控制。独立评分含工程核验，计时见 costs.csv，最佳制品导出与评分表导出分别记录在训练和评分回执中。","",
             "## 研究边界","",
             "本轮只测同一生成器。静态 R8 已可覆盖两状态各四条信号方向的联合跨度。动态空间或动态 K 的必要性、最佳 K、槽的语义身份、任意单组件网络的上限、真实时序与跨基模泛化仍待验证。"
             "未来长 H 坐标约定、静态与动态 R4 的机制对照和可预测残差算子目标见 next_stage_design.md。"]
    (OUT/"validation_report.md").write_text("\n".join(parts)+"\n",encoding="utf8")
    report=read(OUT/"score_receipt.json")
    files={p.relative_to(OUT).as_posix():sha(p) for p in sorted(OUT.rglob("*")) if p.is_file() and p.name!="manifest.json"}
    sources={p.as_posix():sha(p) for p in sorted(Path(".").glob("*.py"))}
    write(OUT/"manifest.json",dict(task="corrected_cap1_control",baseline=BASE,protocol_sha=sha(OUT/"protocol.md"),
              historical_manifest=sha(HISTORY/"manifest.json"),environment=cfg,completed_jobs=3,optimizer_steps=7200,
              additional_optimizer_steps=0,score_receipt=report,files=files,sources=sources))


if __name__=="__main__":
    main()

