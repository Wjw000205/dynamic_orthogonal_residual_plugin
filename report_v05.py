"""Assemble the research report and provenance from immutable scored artifacts."""
import platform
import subprocess
import sys
from pathlib import Path

import pandas as pd
import torch
import numpy as np
from adapt_v05 import OUT,V4,SEEDS,GROUPS,run_dir,read,METHOD
from native import sha,write

ROOT="86833975b43c53361447318197b4343462831ae0"


def main():
    raw_rows=read(OUT/"results.json")
    blocked=[row for row in raw_rows if row["status"]!="OK"]
    if blocked:
        write(OUT/"v05_manifest.json",dict(method=METHOD,reference=ROOT,status="PARTIAL",blocked=blocked,
              completed_systems=sum(row["status"]=="OK" for row in raw_rows)))
        description="\n".join(f"- {row['seed']} / {row['decoder']} / {row['group']}: {row['status']} ({row.get('reason',row.get('failure_reason',''))})" for row in blocked)
        (OUT/"validation_report.md").write_text("# 部分评估\n\n已完成系统的分数见 results.csv，完整配对见 paired_effects.csv。\n\n"+description+"\n",encoding="utf8")
        return
    rows=pd.DataFrame(raw_rows)
    pairs=pd.read_csv(OUT/"paired_effects.csv")
    branch=pd.read_csv(OUT/"branch_metrics.csv").query("mode=='raw'")
    effects=pairs.query("parent=='FULL_MATCHED' and child=='SPACE_MATCHED' and mode=='raw'")
    costs=rows.query("group!='REF_ORIGINAL' and status=='OK'")
    configs={}
    for item in read(OUT/"artifact_audit.json"):
        seed,kind=item["seed"],item["decoder"]
        dest=run_dir(seed,kind)
        configs[f"{seed}/{kind}"]=dict(source=read(V4/"resolved_configs.json")[str(seed)]["config"],adapter=dict(
            method=METHOD,objectives=list(GROUPS),optimizer="AdamW",lr=.001,weight_decay=.0001,betas=[.9,.999],eps=1e-8,
            batch=64,epochs=100,patience=None,K=3,H=16,C=1,normalization="N*K*H*C",ordering_seed=seed+5100,
            head_dropout_seed=seed+5200,encoder_mode="frozen eval",space_loss="squared masked transposed basis coefficient error",
            select="strict lower full raw S_select MSE over epochs 0..100; earliest tie",gate="strict lower S_select raw vs base"),
            groups={g:{k:v for k,v in read(dest/(g+".json")).items() if k in (
                "status","trainable","allowed","best_epoch","batch_order_id","dropout_end_id","per_epoch_supervised","per_head_updates","steps","skipped")}
                    for g in GROUPS})
    write(OUT/"resolved_configs.json",configs)
    assert len(rows)==18 and len(effects)==6 and len(costs)==12 and set(costs.steps)=={2400}
    checks=read(OUT/"space_checks.json")
    grads=read(OUT/"loss_gradient_equivalence.json")
    par=read(OUT/"forward_parity.json")
    worst=lambda k:max(d[k]["max_abs"] for d in checks if "max_abs" in d[k])
    gram=worst("gram")
    member=max(d["membership"]["max_norm"] for d in checks)
    leak=max(v["leakage"]["max_norm"] for d in checks for v in d["cross"].values())
    dot=max(v["inner_product"]["max_abs"] for d in checks for v in d["cross"].values())
    gs={k:max(v[k]["max_abs"] for v in grads) for k in ("loss","raw_mse","grad_space_coeff","grad_raw_3space")}
    report=["# v0.5 固定正交空间的输出头适配","",
        "在已观察的 core/rank4 合成开发集上，空间内监督在六个匹配配对中均降低最终 MSE。scalar 的收益集中在 long 和 cross，DCT 的净收益小得多。没有改变任何空间或实际路由。","",
        "## 相同几何、相同预算的结果","",
        "每组均值等权覆盖 2027、2028、2029，各有 768 个开发样本。主效应定义为 FULL_MATCHED 的 MSE 减去 SPACE_MATCHED 的 MSE。所有系统的 gate 均为 ON，表中 raw 与 gated 数值一致。","",
        "| 家族 | 原样 MSE | FULL MSE | SPACE MSE | 空间监督净降幅 | FULL→SPACE 系数误差 | 固定空间遗漏 |","|---|---:|---:|---:|---:|---:|---:|"]
    decision=[]
    for kind in ("scalar","dct"):
        part=rows[rows.decoder==kind].groupby("group").mean(numeric_only=True)
        ref,full,space=[part.loc[g] for g in ("REF_ORIGINAL",*GROUPS)]
        reduction=effects[effects.decoder==kind].mse_reduction.mean()
        report.append(f"| {kind} | {ref.raw_mse:.6f} | {full.raw_mse:.6f} | {space.raw_mse:.6f} | {reduction:+.6f} | {full.raw_coefficient_error:.6f} → {space.raw_coefficient_error:.6f} | {space.raw_space_omission:.6f} |")
        decision.append([kind+" 空间监督","同权重、固定 Q 的 SPACE 对 FULL",f"三种子平均 MSE 净降 {reduction:.6f}", "本合成开发任务支持"])
    report+=["","| seed | 家族 | FULL 最佳轮 | SPACE 最佳轮 | 配对 MSE 降幅 | 系数误差降幅 | 噪声交叉项降幅 |","|---:|---|---:|---:|---:|---:|---:|"]
    for e in effects.itertuples():
        cell=rows[(rows.seed==e.seed)&(rows.decoder==e.decoder)].set_index("group")
        report.append(f"| {e.seed} | {e.decoder} | {cell.loc[GROUPS[0],'best_epoch']:.0f} | {cell.loc[GROUPS[1],'best_epoch']:.0f} | {e.mse_reduction:+.7f} | {e.coefficient_error_reduction:+.7f} | {e.noise_cross_reduction:+.7f} |")
    report+=["","FULL 相对原样包含续训、共同激活掩码和共同选择规则的综合作用。两个 decoder 的容量和原几何均不同。所有开发数据已被观察，六个配对不能视为六项独立任务。","","## 分支监督与分工","",
        "原模型的三个候选拟合同一观测残差 R。联合求解器已在各状态内产生正交时间基。前向先计算 M_k，再经 Q_kᵀM_k、Q_kQ_kᵀM_k、gate、分量求和和加回基模。基在 H 轴上作用并由输出通道共享。candidate_predictions 保留投影前输出；raw_components 与 components 分别给出投影后及门控后输出。路由从固定 frame 库按合法 context 选择，保留 OOD 与低支持回退。","",
        "本轮 FULL 仅在 rank>0 的样本/头上拟合整个 R。SPACE 以同一 mask 最小化 Q_kᵀ(M_k−R) 的平方范数，对应监督 P_k M_k 拟合 P_k R。两个目标统一除以 N×3×H×C。零秩项无梯度，空监督 head 在该步使用 grad=None。encoder、embedding、DCT 基、路由和 frame 全部冻结。系统只训练历史输出 heads，不给网络增加状态信息。","",
        "| 家族 | 分支 | FULL 平均有符号收益 | SPACE 平均有符号收益 | 增量 | SPACE 活跃样本中的正 / 负数 |","|---|---|---:|---:|---:|---:|"]
    for (kind,head),g in branch.groupby(["decoder","head"]):
        f=g[g.group==GROUPS[0]];s=g[g.group==GROUPS[1]]
        report.append(f"| {kind} | {head} | {f.signed_gain.mean():.6f} | {s.signed_gain.mean():.6f} | {s.signed_gain.mean()-f.signed_gain.mean():+.6f} | {s.positive_n.sum()} / {s.negative_n.sum()} |")
    report+=["","样本计数合计三个 seed，每个 seed 内只计一次。所有非空 head 在各完整开发集上的平均收益为正，部分单样本贡献为负。DCT 的 local 完全空秩且未训练。DCT long 的平均有符号收益在 SPACE 下略降。未投影三头的平均信号误差 FULL→SPACE 在 scalar 从 0.22265 升到 0.43715，在 DCT 从 0.09355 升到 0.20885；最终插件利用的是指定空间内的系数。","",
        "| 家族 / seed | 仅一支 | 两支 | 三支 |","|---|---:|---:|---:|"]
    for row in read(OUT/"results.json"):
        if row["group"]=="REF_ORIGINAL":
            v=row["raw_active_heads_histogram"]
            report.append(f"| {row['decoder']} / {row['seed']} | {v[1]} ({100*v[1]/768:.1f}%) | {v[2]} ({100*v[2]/768:.1f}%) | {v[3]} ({100*v[3]/768:.1f}%) |")
    report+=["","DCT 单支样本全部由 cross 独占八个方向。DCT 的另一类样本执行 long 与 cross，scalar 三个 seed 都有双支和三支样本。原样、FULL、SPACE 的实际状态、原始秩和空间遗漏逐配对完全相同。没有自然零有效分支样本。state_usage.csv 保存逐状态秩、支持和各类回退。输入视图名称没有对应已识别的趋势、周期或因果机制。","",
        "## 固定空间恒等与全窗口核验","",
        "令 δ_k=P_k M_k，R⊥=(I−ΣP_k)R。于是 R−Σδ_k=R⊥+ΣP_k(R−M_k)，这些项两两正交。取 Frobenius 范数平方并按 HC 归一，得到 raw MSE=mean‖R⊥‖²/(HC)+3 L_space。列正交给出 ‖P_k e‖²=‖Q_kᵀe‖²；固定 Q 后对 heads 求导，raw MSE 的梯度为 3 倍空间损失梯度。有限样本下，无噪声系数误差与实际预测 MSE 之间还包含观测噪声交叉项。","",
        f"在每个训练作业首次优化前，用同一批 64 个 P 样本、同一次含 dropout 的候选前向、detach 的 Q 检查。两种损失最大差 {gs['loss']:.3g}，两种目标对参数的梯度最大差 {gs['grad_space_coeff']:.3g}，raw 梯度与三倍空间梯度最大差 {gs['grad_raw_3space']:.3g}。训练阶段没有用生成器的真实状态、方向或 μ。","",
        f"18 个系统全部 768 个开发 origin 的两种口径均已验证。最大有效 Gram 元素偏差 {gram:.3g}，分支归属 Frobenius 偏差 {member:.3g}，跨空间泄漏范数 {leak:.3g}，分支内积绝对值 {dot:.3g}，预测求和逐元素误差 {worst('sum_prediction'):.3g}。系数重构、删除贡献、真实残差和信号/噪声分解均通过锁定容差。各项相对误差及零分母计数见 space_checks.json。零秩 fixture 的 Gram 是空命题。","",
        f"audit 与 prepared 的 full-aux 所有浮点字段最大差 {max(max(v for k,v in p['continuous'].items() if k!='fast_full') for p in par):.3g}，离散字段完全一致；prediction-only 与 full-aux 最大差 {max(p['continuous']['fast_full'] for p in par):.3g}。OFF 等实现 fixture 独立列在 fixture_checks.json。","",
        "## 数据、计算与决定","",
        "P_fit 1536 个观测用于梯度，G_discover 768 个观测曾用于发现固定 Q，新候选通过训练目标或激活掩码间接依赖 G。S_select 512 个观测同时选择 epoch 与部署 gate。development 768 个观测仅在本轮最终评分和事后诊断使用。四段 hash 和原 frame 来源见 artifact_audit.json。旧收益谱只保存在原制品；新制品带 adaptation 来源，冻结 Q 复用且选择重新绑定。","",
        f"正式训练共 12 个作业，每项完整 100 轮、2400 次 AdamW 更新，训练循环合计 {costs.training_seconds.sum():.2f} 秒（含逐 epoch 验证）。六个历史参考零更新。另有 2027 首次执行中三个作业完成 7200 次更新后在无梯度评分导出环节失败，第四个作业被中止，未保存其精确步数与耗时。经用户授权，从原权重重放四个作业；首次权重和分数均未用于比较。物理尝试共 16 次，正式系统没有叠加轮次。达到预算上限不足以证明收敛。","",
        "**研究判断。** 可以进入一个小规模直接系数参数化对照的设计阶段。优先检验匹配容量、相同合法输入、相同总时间秩及标签预算下，直接系数头是否超过已受空间监督的后投影头。必须同时设置经过相同适配的单 cross、global 与 routed 父子比较。当前结果仅识别固定几何内监督的增量；它无法证明三个 head 必需、动态优于全局或重新发现了对新候选最优的空间。DCT 2028 的差仅约 0.000019，应保留其接近持平的幅度。取得独立区间前，暂缓真实数据训练和扩大矩阵。","",
        "[预定样本的 30 页解释图](figures/all_executed_states.pdf)涵盖每个家族/种子中实际选中各状态的首个 origin，含回退状态。每页三种方法共享样本，列出 R、投影目标、执行分量、补空间及基模/最终预测。"]
    (OUT/"validation_report.md").write_text("\n".join(report)+"\n",encoding="utf8")
    decision.extend([["分量空间与求和","全开发窗 raw/gated","归属、泄漏、加法与 prepared 核验通过","保留后投影实现"],
        ["分工","固定 Q 下统计非空分支","DCT local 始终零秩，部分样本只有 cross","禁止将增益归为三结构分工"],
        ["动态/多头必要性","本轮无等预算适配 single/global 对照","证据未辨别","下轮单独对照"],
        ["直接系数预测","尚未训练此候选","同空间监督有配对增量；DCT 幅度小","仅进入小规模公平实验设计"]])
    pd.DataFrame(decision,columns=["问题","比较","证据","决定"]).to_csv(OUT/"decision_table.csv",index=False)
    write(OUT/"v05_manifest.json",dict(method=METHOD,reference=ROOT,protocol_commit="62f723f",training_commit="5a8c651",
        finalization="Historical geometry_diagnostics removed from adapted metadata without changing weights, dependency or gate. All repacked artifacts reloaded and rechecked.",
        reporting_head=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),python=sys.version,os=platform.platform(),
        torch=str(torch.__version__),cuda=torch.version.cuda,device=torch.cuda.get_device_name() if torch.cuda.is_available() else "cpu",
        versions=dict(numpy=np.__version__,pandas=pd.__version__),source_sha256={f.name:sha(f) for f in Path(".").glob("*.py")},
        old_evidence={f:sha(V4/f) for f in ["protocol.md","validation_report.md","mechanism_results.json","decomposition_checks.json","resolved_configs.json",
            "artifact_audit.json","inference_parity.json","v04_manifest.json"]},
        scientific_systems=len(rows),references=6,accepted_training_runs=12,training_attempts=16,formal_optimizer_steps=int(costs.steps.sum()),
        formal_training_seconds=float(costs.training_seconds.sum()),extra_discarded=dict(seed=2027,completed_jobs=3,completed_updates=7200,
            interrupted_jobs=1,interrupted_updates=None,interrupted_update_bounds=[0,2400],elapsed_seconds=None,authorization="user approved identical replay; see protocol amendment"),
        source_and_selection="artifact_audit.json and checkpoint_selection.json",data_use=dict(fit="direct gradient",
            geom="indirect via archived Q and activation",select="checkpoint and gate",test="previously observed development"),
        blocked=[],not_run=["base or real-data training","direct coefficient head","new single/global training","new independent confirmation"],
        files={p.relative_to(OUT).as_posix():sha(p) for p in OUT.rglob("*") if p.is_file() and p.name!="v05_manifest.json" and p.name!="training.log"}))


if __name__=="__main__":
    main()
