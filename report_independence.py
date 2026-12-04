"""Create the research report from scored rows. Verify bindings and the archived training traces."""
from pathlib import Path
import numpy as np
import pandas as pd
import torch

from adapt_v05 import read
from diagnose_independence import OUT
from native import sha,write
from report_cap1_control import md
from score_independence import summarize


def main():
    origins=pd.read_csv(OUT/"origin_metrics.csv.gz")
    assert not origins.duplicated(["split","arm","seed","origin"]).any()
    assert len(origins)==3*5*2*768
    effects,summary=summarize(origins)
    for name,replay in (("paired_effects",effects),("paired_summary",summary)):
        pd.testing.assert_frame_equal(pd.read_csv(OUT/(name+".csv")),replay,atol=1e-12,rtol=1e-12)
    systems=pd.read_csv(OUT/"systems.csv")
    new=systems[systems.split=="fresh"]
    by_seed=new.pivot(index="seed",columns="arm",values="gated_mse")[["shared","private","wide","cap1","v05"]]
    avg=new.groupby("arm").mean(numeric_only=True)
    training=pd.read_csv(OUT/"training.csv")
    assert training.new_steps.sum()==14400 and new.gate.all()
    traces=[]
    for row in training.itertuples():
        if not row.new_steps:
            continue
        root=OUT/"runs"/str(row.seed)/row.arm
        best=root/"best.pt"
        rec=torch.load(best,map_location="cpu",weights_only=True)["training"]
        assert sha(best)==row.best_sha
        assert rec["sources"]["code"]=={f:sha(Path(f)) for f in rec["sources"]["code"]}
        assert rec["sources"]["protocol_sha"]==sha(OUT/"protocol.md")
        assert len(rec["trace"])==101 and not any(rec["state_updates"])
        traces.extend(dict(seed=row.seed,arm=row.arm,**step) for step in rec["trace"])
    pd.DataFrame(traces).to_csv(OUT/"curves.csv",index=False)
    audit=read(OUT/"diagnostics.json")
    geo=pd.read_csv(OUT/"geometry_detail.csv")
    checks=pd.DataFrame([{k:entry[k] for k in ("max_abs","normalized_max_abs")}|dict(seed=r["seed"],check=name)
                         for r in audit["checks"] for name,entry in r["geometry"].items()])
    cov=pd.read_csv(OUT/"coverage.csv").groupby(["target","slot"]).mean(numeric_only=True)
    pairs=pd.read_csv(OUT/"gradient_pairs.csv")
    norms=pd.read_csv(OUT/"gradient_norms.csv")
    impacts=pd.read_csv(OUT/"one_step.csv")
    off=impacts[impacts.updated_slot!=impacts.measured_slot].copy()
    off["harm"]=off.loss_change>1e-8
    off["help"]=off.loss_change< -1e-8
    off["near"]=~(off.harm|off.help)
    impact_summary=off.groupby(["scope","seed"])[["harm","help","near"]].mean()
    grad_summary=pairs.groupby(["scope","seed"]).cos.agg(n="count",median="median",lowest="min",highest="max",negative=lambda x:(x.dropna()<0).mean())
    # Retain the diagonal (the supervised slot's own update) as well.
    matrix=impacts[impacts.scope=="mixed"].pivot_table(index="updated_slot",columns="measured_slot",values="loss_change")*1e6
    matrix.to_csv(OUT/"mean_update_matrix_micro_mse.csv")
    isolation=pd.read_csv(OUT/"private_isolation.csv")
    independent=isolation[isolation.updated!=isolation.measured]
    assert independent.private_grad_absent.all() and (independent.max_abs_change==0).all()
    linear=pd.read_csv(OUT/"core_input_probe.csv")
    latency=pd.read_csv(OUT/"timing.csv").groupby("arm").median_ms.mean()
    costs=training.groupby("arm").agg(predictor=("trainable","mean"),frozen_encoder=("frozen_encoder","mean"),
        fixed_rotations=("fixed_rotation_entries","mean"),new_steps=("new_steps","sum"),
        training_s=("train_s","mean"),validation_s=("validation_s","mean"),peak_bytes=("peak_allocated_bytes","max"))
    costs["peak_MiB"]=costs.pop("peak_bytes")/2**20
    costs["batch64_ms"]=latency
    contrasts=summary[(summary.split=="fresh")&(summary.metric=="gated_mse")]
    report=["# 固定正交空间里的表达能力与组件学习","",
        "**已执行实验支持。** 六组件完全私有化消除了单槽更新对其他槽的影响，但没有带来一致的留出收益。"
        "三个已固定模型等权，部署 MSE 为共享窄网 0.035070、私有网 0.036391、近等参数共享宽网 0.031759。"
        "私有网在两个 seed 小幅超过共享窄网，在另一个 seed 明显较差；共享宽网在三个 seed 都优于私有网。"
        "在相同输入与固定几何下，读出的参数化与有限训练影响空间内预测。空间覆盖已很高，当前数据没有要求为每个槽分配一套完整网络。","",
        "## 预先锁定的留出比较","",
        "**已执行实验支持。** 同一批 768 个新合成 origin，15 个已选制品，全部 gate 为 ON。"
        "左减右为正表示右侧误差较低。cap1 是历史 corrected CAP1 fixed，v05 是历史 DCT SPACE；v05 的预训练起点与总预算不同。","",
        md(by_seed.reset_index()),"",md(contrasts[["left","right","mean","conditional_se","lower","upper"]]),"",
        "条件性正态近似区间按每个 origin 先平均三对损失差再计算。训练 seed 总体的不确定性未估。"
        "shared−private 的区间跨零，无法判为等效；wide−private 的方向在三对中一致。"
        "同样本上的这些比较共享观测。2027 的 shared−private 单 origin 极小值约 −2.094，该样本计入全部汇总。","",
        md(avg[["raw_mse","gated_mse","raw_mae","gated_mae","omission","coefficient_error","executed_K","executed_R"]].reset_index()),"",
        "这些评分及分解可在 systems.csv、component_scores.csv、origin_metrics.csv.gz 复算。omission 对 μ 在联合空间外的分量计量，"
        "coefficient_error 对各槽相对 P_k μ 的误差求和。留出上的覆盖基本相同，主要差异发生在空间内。"
        "历史 v05 的 0.028489 仍是实际最小 MSE。development 的三个归档系统按 SHA 和原报告回放，均值差通过 5e−6 门限。","",
        "## 目标、候选和最终输出","",
        "**代码直接保证。** 网络用 P_k Z 条件化每个槽的读出。隐藏表示和由 64 个权重合成的候选 M_k 可含空间外成分；"
        "监督与最终修正分别是 Q_kᵀe 和 Q_k Q_kᵀM_k。正交性按每个目标通道的 H 轴建立。完整构造、共享关系和推导见 audit_and_theory.md。","",
        "**已执行实验支持。** 以下是归档共享窄网在三份 P_fit 的平均能量，分母均为 NHC。μ 为生成器已知条件均值，只在诊断使用。","",
        md(cov.xs(0,level="slot")[["energy","inside","outside","outside_fraction","raw","gated"]].reset_index()),"",
        md(cov.loc["observed"][["target_energy","prediction_error","gain"]].join(
            cov.loc["signal"][["target_energy","prediction_error","gain"]],rsuffix="_mu").reset_index()),"",
        "六个活跃槽的信号能量均可观，信号口径的预测误差均小于目标能量。此处没有一个高能量槽表现为基本不可预测。"
        "空间遗漏和预测误差均按原始投影后输出测量。生成器噪声的理论每项方差为 0.15²=0.0225，"
        "它构成观测风险的重要部分；各臂对同一未来噪声实现配对。","",
        f"按三份 P_fit 的活跃候选能量加权，候选落在各自槽外的比例为 "
        f"{100*geo.outside_candidate_energy_sum.sum()/geo.candidate_energy_sum.sum():.2f}%。"
        f"最终输出的跨槽最大绝对内积为 {geo.max_abs_inner.max():.3g}，最大绝对归一化内积为 "
        f"{geo.max_abs_cos.max():.3g}；跨槽基列内积绝对值最大 {geo.max_cross_basis.max():.3g}。"
        "未用候选的全空间误差评价预测成败。下表为逐 seed 最大值；归一化列以本 seed 检测到的最大参考量为尺度，"
        "零参考记为空。空槽和零秩状态另用结构夹具验证。","",
        md(checks.groupby("check")[["max_abs","normalized_max_abs"]].max().reset_index(),10),"",
        "## 共享更新的实际影响","",
        "**已执行实验支持。** 诊断固定归档权重、几何、数据与路由，每个 seed 取前四个混合训练批，"
        "每个路由状态另取最多两个 64 样本批（全局回退容许小批）。两种抽样有重叠。"
        "按状态编号只解释 seed 内的路由，梯度统计不给训练总体显著性。39 个批次上有 585 对有效梯度，逐批范数和配对余弦见 CSV。","",
        md(grad_summary.reset_index()),"",
        "在同一副本起点以单槽损失做一次 .001 SGD 更新。下表为混合批次的均值矩阵，行为更新槽、列为被测槽，"
        "单位为 10⁻⁶ MSE，正数表示损失上升。按 seed、批次、状态记录的完整预测 RMS 变化及损失差在 one_step.csv。","",
        md(matrix.reset_index(),3),"",
        "下表按跨槽损失变化计数。harm 与 help 的描述性死区为 ±10⁻⁸ MSE，near 包括舍入量级变化。"
        "混合批次与分状态批次均出现帮助和干扰。检查点附近的单步 SGD 反映局部方向，实际训练使用 AdamW。","",
        md(impact_summary.reset_index(),3),"",
        f"每个批次最大单槽梯度范数份额的均值为 {norms.groupby(['scope','seed','batch','state']).norm_share.max().mean():.3f}，"
        f"最大值 {norms.norm_share.max():.3f}。分槽能量、范数及其在总梯度方向的投影份额如下。"
        "高能量槽没有持续占据大部分共享梯度；份额指梯度，未按 AdamW 历史矩估算真实参数位移。","",
        md(norms.groupby("slot")[["energy","norm","norm_share","projection_share"]].mean().reset_index()),"",
        f"私有网实际选中制品上的 18 次单槽副本更新中，{len(independent)} 个非目标槽检验全部 grad=None，"
        "输出最大变化为零。多目标结构测试还检查了全图中非目标输出对指定 θ_k 的反向导数。"
        "这建立了参数隔离，也显示局部梯度冲突和留出风险的负迁移是两个不同的实证问题。","",
        "## 输入还保留多少信息","",
        "**在明确条件下的数学推论。** 用 [1,0,3,0] 与 [0,3,0,1] 各重复 24 次，只改变一个非目标通道，固定全部目标历史与 B。"
        "两列互为反序，精确算术中均值、标准差、相邻差 RMS、lag 相同；每个周期的中心化一次矩为零，故斜率也相同。"
        "定义可预测残差为该通道末值乘相同的联合空间单位方向，则两份真系数分别为 0 和 1，理想的相同压缩输入只能给出同一预测。","",
        "**已执行实验支持。** 96 步 FP32 实验的五项统计有约 10⁻⁷ 级差，逐张量 bit_equal 见 diagnostics.json，"
        "没有把数值接近当作逐位相同。该例在 core 生成器上的两份非目标通道均值都为 1，core 真信号相同。"
        "另在每个 P_fit 的前 1,024 例用最小二乘从 ctx 与首个 query 读取四项实际生成器统计，在后 512 例测量 R²。"
        "探针从固定输入能恢复大部分与本任务相关的变化，但不能证明压缩无损。","",
        md(linear.pivot(index="role",columns="seed",values="r2_against_fit_mean").reset_index()),"",
        "## 成本与决策","",
        md(costs.reset_index(),3),"",
        "**已执行实验支持。** predictor 是实际进入优化器状态的参数数目，两新增臂均与其全部预测参数相等。"
        "训练时使用预编码缓存。预测时另有 14,688 个冻结编码参数参与前向；320 个固定旋转条目单列。B/C 直接使用 U，"
        "A 的旧入口按零旋转生成同一组基列。B 的六套私有网络从 A 的同一份随机初始 predictor 复制，每套无存储别名。"
        "C 比 B 多 798 个有效参数（0.227%）。改变容量也改变有限预算下的优化轨迹，故容量与优化的独立贡献无法从这三臂唯一拆解。"
        "train/validation 秒数按单作业平均，峰值显存跨 seed 取最大。batch64_ms 是 prepared 预测在本轮相同设备上的每 seed 12 次计时中位数的均值，"
        "基模预测已缓存。归档训练耗时来自早先运行，GPU 负载与时钟未锁。共享重复计算槽描述，参数匹配没有匹配 FLOPs。","",
        "**已执行实验支持。** 在本合成任务上，优先保留冻结编码和共享预测网络。当前主改进空间在可预测信号的空间内拟合。"
        "宽共享网三对都优于窄共享网，说明在六槽模型中容量/参数化有用；固定 CAP1 仍以更少参数取得相近的平均风险。"
        "局部有害共享更新已测到，全网络私有化相对共享网的泛化优势未建立。没有逐层消融证据要求 features、temporal、embedding 或 readout 中任何一层必须私有。","",
        "**尚待验证的假设。** 下一轮只测一个更改：在固定 U、相同输入的 CAP1 中，直接以可追溯的有序 U 坐标读出八个系数，"
        "配对现有坐标合成头，并控制训练与有效参数预算。理由是 CAP1 已接近更宽的六槽共享网，且归档六槽诊断发现候选的大量能量被投影消去。"
        "泄漏仅是机制线索，不能证明直接系数头会改善预测。现有结果没有建立继续扩宽、重新学习空间或引入时序编码的必要性。"
        "真实基模、跨数据集和学习真实语义机制仍待独立验证。"]
    (OUT/"validation_report.md").write_text("\n".join(report)+"\n",encoding="utf8")
    sources={p.name:sha(p) for p in Path(".").glob("*.py")}
    files={p.relative_to(OUT).as_posix():sha(p) for p in sorted(OUT.rglob("*")) if p.is_file() and p.name!="manifest.json"}
    write(OUT/"manifest.json",dict(audit_head=audit["head"],sources=sources,files=files,
        protocol_sha=sha(OUT/"protocol.md"),formal_jobs=6,formal_updates=14400,
        shared_copy_sgd_updates=len(impacts[impacts.updated_slot==impacts.measured_slot]),
        private_copy_adamw_updates=len(isolation[isolation.updated==isolation.measured]),
        neural_retraining_of_controls=0,failed_formal_jobs=0,incomplete_formal_jobs=0,
        tests_sha=sha(OUT/"tests.log"),environment=read(OUT/"runs/2027/private/start.json")["environment"]))


if __name__=="__main__":
    main()
