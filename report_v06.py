"""Summarize paired development evidence and retain source/receipt identities."""
import json
import platform
import subprocess
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from adapt_v05 import read,SEEDS
from native import sha,write
from train_v06 import OUT,folder

BASE="b2b9baf8009629fa0c5e0a02196106dcb6e055b5"


def main():
    results=pd.read_csv(OUT/"results.csv")
    audit=read(OUT/"pair_audit.json")
    paired=pd.read_csv(OUT/"paired_effects.csv")
    cost=pd.read_csv(OUT/"costs.csv")
    latency=pd.read_csv(OUT/"deployment_latency.csv")
    usage=pd.read_csv(OUT/"state_usage.csv")
    feature=pd.read_csv(OUT/"feature_rank.csv")
    structure=read(OUT/"structural_checks.json")
    histories=[];checked=[];searches=[]
    for seed in SEEDS:
        search=read(folder(seed,6)/"partition/search.json")
        searches.extend(search["states"])
        for cap in (1,6):
            rec=torch.load(folder(seed,cap)/"best.pt",map_location="cpu",weights_only=True)["training"]
            histories.append(dict(seed=seed,cap=cap,best_epoch=rec["best_epoch"],code=rec["sources"]["code"],
                trace_count=len(rec["trace"]),best_sha=sha(folder(seed,cap)/"best.pt")))
        for dest in (folder(seed,1),folder(seed,6),folder(seed,6)/"partition"):
            checked.append(read(dest/"score.json")["max_errors"])
    edits=sum(len(r) for state in searches for r in state["rounds"])
    accepted=sum(len(state["accepted"]) for state in searches)
    partial=sum(state["status"]!="OK" for state in searches)
    means=results.groupby("system").mean(numeric_only=True)
    historical=np.mean([v["archived"] for v in structure["legacy_replay"]])
    raw=paired.query("metric=='raw_mse' and parent=='GROUP_CAP1'")
    lines=["# v0.6 动态正交分量开发报告","",
      "在冻结联合八维空间内，六个条件化组件加可学习旋转，在三个已观察合成 seed 上都优于单联合组件。新方法仍弱于 v0.5 DCT SPACE 历史参考。发现集分组搜索保留了全部父分区。","",
      "## 同样本预测与历史参考","",
      "| seed | CAP1 最佳轮 / MSE | CAP6 最佳轮 / MSE | CAP6 净降低 MSE | G 搜索后 MSE | v0.5 DCT SPACE MSE |","|---:|---:|---:|---:|---:|---:|"]
    for seed in SEEDS:
        data=results[results.seed==seed].set_index("system")
        a,b,c=[data.loc[s] for s in ("GROUP_CAP1","GROUP_CAP6","PARTITION")]
        old=next(v for v in structure["legacy_replay"] if v["seed"]==seed)
        lines.append(f"| {seed} | {a.best_epoch} / {a.raw_mse:.6f} | {b.best_epoch} / {b.raw_mse:.6f} | {a.raw_mse-b.raw_mse:+.6f} | {c.raw_mse:.6f} | {old['mse']:.6f} |")
    a,b,c=[means.loc[s] for s in ("GROUP_CAP1","GROUP_CAP6","PARTITION")]
    lines+=["",f"三种子等权平均，CAP1→CAP6 的 MSE 为 {a.raw_mse:.6f}→{b.raw_mse:.6f}，MAE 为 {a.raw_mae:.6f}→{b.raw_mae:.6f}。配对 MSE 降幅 {raw.reduction.mean():.6f}。九个系统的 gate 均为 ON，raw 与 gated 风险相同。冻结 B 的平均 MSE 为 {a.base_mse:.6f}。旧 DCT SPACE 平均 MSE 为 {historical:.6f}，比新 CAP6 低 {b.raw_mse-historical:.6f}；历史参数化、起点和既往监督预算不同。","","v0.5 的结果表复核出 scalar FULL→SPACE 0.167117→0.132147、DCT 0.029415→0.029201，DCT 2028 的净收益约 0.000019。该轮 local 在 DCT 中为空秩。原编码、几何和选择制品可通过旧入口回放，未重跑 FULL/SPACE 训练。","",
      "## 读出能力、分量和搜索","",
      f"每个 seed 含 768 个开发 origin。CAP1 的执行结构为 [8]，CAP6 和本次派生结果均为 [2,2,1,1,1,1]。各臂均设置八个槽；实际非空数分别为 1 和 6，合计时间秩均为 8。实际输出非零数与结构非空数在这些开发样本中一致。OOD 回退在三个 seed 分别为 10、4、6 个窗口，低支持触发为零。旧联合空间外的观测残差能量均值 {a.raw_union_omission:.6f}；变化来自相同联合跨度中的预测。","","CAP1 的八维组件中，QᵀZ 在 1,756 个样本的数值秩为 5，在 548 个样本中为 6。CAP6 的 9,216 个一维组件观测数值秩为 1，4,608 个二维组件观测为 2。阈值和逐槽计数见 feature_rank.csv。CAP1 的有效特征秩受限，为解释差距提供诊断线索；本主比较同时更改条件化分组和有效的跨组件旋转能力，未把二者的贡献分别识别。","",
      f"三个最佳 CAP6 父模型各自在 G_discover 上固定网络和旋转；对 {len(searches)-partial} 个有支持的状态评估 {edits} 个候选编辑，接受 {accepted} 个。三个全局回退组分别仅有 7、5、5 个实际 G 样本，保留父 plan。三个派生系统在开发集逐 origin 的 raw/gated MSE、MAE 都与父模型相同。零读出 fixture 通过五次合并从六个组件降至一个，说明接口能够改变 K。开发实验未展示按状态自适应数量的预测增益。","",
      "CAP6 六个非空槽的平均有符号贡献均为正，但每槽均含负收益样本。component_metrics.csv 同时列出负数、能量和固定 gate 的删除差；其中空槽和输出恰好为零的情况单独计数。这个贡献只适用于固定输出上的平方误差分解。","",
      "## 数学、兼容与信息碰撞","",
      f"在同一次含非零读出的前向中，raw 风险与遗漏加空间损失的绝对差为 {structure['errors']['risk_identity']:.3g}；对共享参数、旋转参数的梯度最大差分别为 {structure['errors']['shared_gradient']:.3g}、{structure['errors']['rotation_gradient']:.3g}。跨组件旋转的构造例改变总预测 {structure['cross_rotation_change']:.3g}，旋转参数梯度范数 {structure['rotation_grad_norm']:.3g}。同组件换基、系数协变、同步置换和事后固定系数重分组均在锁定容差内。证明与适用前提见 architecture.md。","",
      f"九个已评分系统中，最大分量归属逐元素误差 {max(v['raw_membership'] for v in checked):.3g}，跨组件内积绝对值 {max(v['raw_orthogonal'] for v in checked):.3g}，固定删除误差 {max(v['raw_delete'] for v in checked):.3g}，预测相加误差 {max(v['raw_sum'] for v in checked):.3g}。全部开发 origin 的 full-aux、prediction-only 和 prepared 均通过 parity。","",
      "两条合法历史 u 和 reverse(u) 的端点差为 −1/+1，而五项统计在精确算术下相同。L=96 的 FP32 路径有少量舍入差；附加 L=65 的相同形状单样本前向得到逐位相同的统计、encoder、query 与状态，目标在同一非零方向上的系数仍相反。这是结构反例，不能据此估计 core 或真实任务的泛化下界。","",
      "## 成本与数据边界","",
      "| 臂 | 共享 / 旋转参数 | 梯度更新次数（三 seed） | 训练 / 验证秒（三 seed） | 训练峰值 MiB | prepared 预测 ms/批 |","|---|---:|---:|---:|---:|---:|"]
    for s in ("GROUP_CAP1","GROUP_CAP6"):
        g=cost[cost.system==s]
        t=latency[(latency.system==s)&(latency.path=="prepared_fast")].median_ms.median()
        lines.append(f"| {s} | {int(g.shared_params.iloc[0])} / {int(g.rotation_params.iloc[0])} | {g.update_count.sum()} | {g.training_s.sum():.2f} / {g.validation_s.sum():.2f} | {g.peak_training_allocated.max()/2**20:.2f} | {t:.3f} |")
    lines+=["",f"每作业 100 轮、2,400 步，合计 {audit['optimizer_steps']} 步。每套常驻模型 73,632 个参数；58,944 个参数获得过 AdamW 状态，包括 320 个旋转参数。CAP1 的联合内部旋转在数学上不改变预测；被优化器访问并不等同于表现出独立预测作用。前三个 seed 的 G 搜索合计 {sum(read(folder(seed,6)/'partition/search.json')['seconds'] for seed in SEEDS):.3f} 秒。每 seed 的 P/S 特征缓存有效载荷 1,589,248 字节。编码、缓存、导出、选择和精确计时范围见 pair_audit.json、costs.csv、deployment_latency.csv、memory_profile.csv。","",
      "同样的优化步数不代表同样的算量。例如 H16/C1 时共享特征层每样本约 167,936 个线性 MAC；每个实际计算的组件仅两层时间卷积另需 402,432 个 MAC。此处未计池化、投影、旋转、访存等操作。六个组件复用参数但重复计算条件化描述。延时为同 GPU、缓存 B、batch 64 的墙钟时间；数值受设备负载影响，不能外推到包含基模的吞吐量。","",
      "数据用途为 P_fit 直接梯度、S_select 选父模型与部署 gate，旧联合基间接依赖 G。派生系统再使用 G 标签搜索归属、S_select 重选 gate。development 已在此前观察，未用于本次搜索、选轮或分组数选择。三个 seed 没有创造三个独立数据集。","",
      "**证据判断。** 任意 K 的容器与几何已用 K=1/3/5/6/8、R12 的九个非空组件、65 槽稀疏使用、批内混合秩、空空间、OFF 和低支持 fixture 验证。经过神经训练的是 R8 的 CAP1 和 CAP6 两个臂，各三个 seed；派生编辑搜索无额外神经训练。没有在真实数据或未观察的独立区间验证性能。下一轮宜把表示能力和旋转效应分开控制，并保留同信息的强历史参考。本轮没有依据替换默认部署模型。后续输入方案见 token_encoder_design.md。"]
    (OUT/"validation_report.md").write_text("\n".join(lines)+"\n",encoding="utf8")
    pd.DataFrame([
        ["任意 K 与独立于 V 的总秩","结构 fixture","R8 五种分组、R12 九组件、65 槽","接口成立"],
        ["多组件条件预测加内部旋转","三 seed 同 origin 开发训练",f"相对 CAP1 平均降低 MSE {raw.reduction.mean():.6f}","支持整体机制；K 与旋转仍混合"],
        ["G 上派生数量","同父制品发现集局部搜索",f"{edits} 个候选；接受 {accepted} 个","未建立自适应数量收益"],
        ["历史强基线","v05 回放",f"DCT SPACE {historical:.6f}","新系统尚未超过历史参考"],
        ["顺序信息损失","零训练碰撞","同表示，系数 −1/+1","保留 token 设计，任务实际损失待确认"]
    ],columns=["问题","证据","观察","决定"]).to_csv(OUT/"decision_table.csv",index=False)
    write(OUT/"manifest.json",dict(reference=BASE,protocol_commit="9933e5b",training=histories,
        reporting_head=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
        model_version="component-v06.1",python=platform.python_version(),torch=str(torch.__version__),
        cuda=torch.version.cuda,gpu=torch.cuda.get_device_name() if torch.cuda.is_available() else None,
        training_jobs=6,optimizer_steps=total_steps(histories),training_failures=0,training_replays=0,extra_training_seconds=0,
        stage_cost_files=["costs.csv","deployment_latency.csv","memory_profile.csv","pair_audit.json"],
        cost_notes="Source training cache includes encoding, routing and assembly. Separate wall-clock split in post-run cache_profile. Other process load unknown.",
        source_sha256={p.name:sha(p) for p in Path(".").glob("*.py")},
        files={p.relative_to(OUT).as_posix():sha(p) for p in OUT.rglob("*") if p.is_file() and p.name!="manifest.json"},
        blocked=[],not_run=["real or independent validation","head32→128","token encoder training","new base training"]))


def total_steps(histories):
    return sum(torch.load(folder(v["seed"],v["cap"])/"best.pt",map_location="cpu",weights_only=True)["training"]["steps"] for v in histories)


if __name__=="__main__":
    main()
