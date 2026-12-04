"""Build the human-readable first-round report from the admitted artifacts."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from oci_study import PRIMARY, ROOT, read
from native import sha


def table(frame):
    frame = frame.copy()
    for col in frame.select_dtypes(include="floating"):
        frame[col] = frame[col].map(lambda x:f"{x:.6f}" if np.isfinite(x) else "—")
    header = "| "+" | ".join(frame.columns)+" |"
    return "\n".join([header,"|"+"---|"*len(frame.columns)]+
                     ["| "+" | ".join(map(str,row))+" |" for row in frame.itertuples(index=False,name=None)])


def main():
    scores = pd.read_csv(ROOT/"primary.csv").set_index("arm")
    full,cap = scores.loc["full"],scores.loc["cap1"]
    seeds = pd.read_csv(ROOT/"by_seed.csv")
    paired = pd.read_csv(ROOT/"paired.csv").query("metric=='signal'")
    native = read(ROOT/"native_interface.json")
    costs = []
    for seed in PRIMARY:
        for item in (ROOT/f"runs/{seed}").glob("*/training.json"):
            r = read(item)
            costs.append(dict(seed=seed,arm=item.parent.name,trainable=r["fit_parameters"],frozen=r["frozen_parameters"],
                              total=r["total_parameters"],seconds=r["seconds"]+r.get("preceding_seconds",0),
                              selected=r.get("best_epoch"),cap=len(r.get("curve",[]))-1))
    costs = pd.DataFrame(costs)
    costs.to_csv(ROOT/"costs.csv",index=False)
    latency = pd.read_csv(ROOT/"latency.csv").query("seed in @PRIMARY").groupby("arm").inference_ms.mean()
    cost = costs.groupby("arm")[["trainable","frozen","total","seconds"]].mean()
    for k in ("trainable","frozen","total"):
        cost[k] = cost[k].astype(int)
    cost["batch64_ms"] = latency
    cost["selected_epochs"] = costs.sort_values("seed").groupby("arm").selected.apply(
        lambda x:", ".join(str(int(v)) for v in x if pd.notna(v)))
    parts = pd.read_csv(ROOT/"components.csv").query("arm=='full' and seed in @PRIMARY").groupby("slot")[["energy","gain","negative"]].mean()
    tail = pd.read_csv(ROOT/"tails.csv").query("arm=='full' and fraction==.01").set_index("metric")
    swaps = pd.read_csv(ROOT/"fit_role_swap.csv").query("arm=='full'")[["seed","rms_response_ratio","response_cosine"]]
    receipt = read(ROOT/"score_receipt.json")
    assert receipt["admitted"]==sha(ROOT/"admitted.json")
    order = ["cap1","v05","initial","full","local","no_birth","plain","single","frozen_mlp","mlp","aligned_mlp","ridge","shared","private","wide"]
    core = scores.loc[order,["signal","obs_coef","mse","mae"]].copy()
    core["eta_CAP1"] = 1-core.signal/cap.signal
    block = seeds.query("arm=='full'")[["seed","signal","obs_coef","mse","mae"]].copy()
    block["geometry_seed"] = block.seed.replace({3101:2027,3102:2028})
    ablations = paired.set_index("reference").loc[["initial","local","no_birth","plain","single","frozen_mlp","mlp","aligned_mlp"]]
    metric = ablations[["reference_minus_full","lower","upper"]].reset_index()
    text = f"""# OCI-Net 正交系数交互网络首轮报告

后续在两批独立确认样本上进行了通道混合干预、分层探针和同预算简单读出比较。[完整机制诊断](diagnosis/README.md)

**本轮未达到 50% 目标。** 三组原始几何配对上，CAP1 的新测试集信号系数 MSE 为 {cap.signal:.8f}，减半阈值为 {cap.signal/2:.8f}。完整 OCI-Net 得到 {full.signal:.8f}，误差是 CAP1 的 {full.signal/cap.signal:.2f} 倍，η_signal 为 {100*(1-full.signal/cap.signal):.2f}%。阶段 B 只消除了自有初始头误差的 {100*(1-full.signal/scores.loc['initial','signal']):.2f}%。与历史 v0.5、直接系数 MLP、时间读出后对齐到实际基的 MLP 比较，OCI-Net 的误差均更高。

## 固定条件与统计单位

在新模型结果揭晓前登记测试 seed 827461503。fit、geom、select、test 的生成器规模分别为 1536、768、512、768。已有 geom 的作用保存在每个历史 bank 中。复用了各自原始 fit/select、尺度与路由；未对几何做梯度更新。合成 B 是生成器给出的预测，数值单位为生成器原始单位，无额外标准化。真实输入若为原生标准化单位，则 B、标签和输出也用同一 train scaler；还原到原量纲时每目标通道乘原训练标准差并加均值。

主比较在 2027、2028、2029 三组不同的训练数据与独立归档几何上等权。3101、3102 是新增的网络初始化和批序，分别复用 2027、2028 的数据与几何。五个初始化都保留，额外两次不进入与三个历史 checkpoint 的主估计。所有模型评价同一批 768 个独立合成 origin。先对每个 origin 的三份模型差取平均，再计算条件均值和 95% 正态近似区间；区间不涵盖重新训练或几何发现的不确定性。

所有新神经臂只用观测残差学习。A、B 各 24 轮，每批 128，各 288 步，AdamW 学习率 0.002，weight decay 0.0001。每轮验证，含 epoch 0，严格改善才替换。基模预测更好时选择整体回退，入选的主要神经系统均开启。直接 MLP 用 48 轮 576 步。历史 checkpoint 的优化预算和预训练不同。先核验全部制品身份再评分，一共 {receipt['models']} 个模型–训练 seed 组合、{receipt['model_origin_rows']:,} 行配对记录。[预先固定的协议](protocol.json) · [评分回执](score_receipt.json) · [归档审计](audit.md)

## 新测试集

signal 表示空间内相对合成条件均值的系数 MSE，obs_coef 使用含噪的观测目标。两者均按 NHC 归一化。mse 和 mae 直接比较最终预测与观测 Y。

{table(core.rename_axis("arm").reset_index())}

未修正 B 的观测 MSE 为 {full.base:.8f}。固定几何的信号空间遗漏为 {full.signal_omission:.8f}；将真实信号投到同一空间后，与带噪 Y 比较所得先知 MSE 为 {full.signal_oracle_mse:.8f}。CAP1 与该先知的剩余观测风险差距减半对应 {(cap.mse+full.signal_oracle_mse)/2:.8f}，仅作参照。OCI-Net 的空间外观测误差 {full.obs_omission:.8f} 加观测系数风险 {full.obs_coef:.8f}，与最终观测 MSE 在浮点容差内一致。

| 臂 | 构造 |
|---|---|
| initial / full | 同一独立 A 路径；full 加两层交互和精确联合径向／切向修正。 |
| local / no_birth | local 将每层边限制为自边，邻居描述和向量消息均局部化；最终集合径向头仍是联合的。no_birth 去掉每层标量时间场生成。 |
| plain / single | plain 直接输出两层相加后的联合系数。single 保持 R、U、路由和锚点不变，改为一个秩 8 组件。 |
| mlp / aligned_mlp | 两层 GELU 隐藏层，输入完整展平 X、B 和实际路由的 one-hot。固定 bank 下状态唯一确定 U 与 owner。mlp 输出该状态有序基中的八个坐标；aligned_mlp 输出共享时间场，最后用当前 Uᵀ 对齐。两种坐标处理均重建到同一 U。 |
| frozen_mlp | 同一份阶段 A encoder、初始头及权重完全冻结。展平 Z 和状态的 MLP 在初始头上增加投影修正，按相同阶段 B 预算训练。 |
| ridge | 依据可观测 B 的符号选择一套线性映射，以截距、目标末四步均值、目标前六步均值和两个已观测通道的历史均值拟合观测时间残差，再投影。λ=0.001。这是利用生成器结构知识的简单参照。 |

### 完整模型逐初始化结果

{table(block)}

[所有模型逐 seed](by_seed.csv) · [同 origin 原始记录](origin_metrics.csv.gz) · [完整比较](primary.csv)

## 归因与误差分解

下表为参照臂减完整模型的空间内信号系数 MSE。正值表示完整模型误差较小。

{table(metric)}

跨组件消息、完整生成和径向参数化的单项差值都小，配对区间均跨零。去生成和 local 是重新拟合后的对照；这些区间也不能证明等效。K=1 同样接近完整模型。在相同冻结 Z 上，简单 MLP 的主均值反而更低，逐 seed 幅度不一。时间对齐 MLP 将 CAP1 信号误差消除 {100*(1-scores.loc['aligned_mlp','signal']/cap.signal):.2f}%。当前结果支持先处理历史条件信号的读出和坐标对齐，尚不能支持多组件条件系数交互的性能主张。[配对区间](paired.csv)

以新初始头为锚点，合成信号的长度项为 {full.anchor_signal_length:.8f}，夹角项为 {full.anchor_signal_angle:.8f}，平均余弦 {full.anchor_signal_cos:.6f}。另一套线性正交分解为径向 {full.anchor_signal_radial:.8f}、切向 {full.anchor_signal_tangential:.8f}。完整模型的剩余误差按同一初始锚点分解为径向 {full.signal_residual_radial:.8f} 和切向 {full.signal_residual_tangential:.8f}；若改以最终预测自身作长度／夹角分解，则为 {full.final_length:.8f} 和 {full.final_angle:.8f}。旧 CAP1 的百分比未用于这些计算。观测目标的对应分解也保存在原始记录中。

三个主要模型中，近零锚点比例为 {full.anchor_signal_near:.2%}（τ=1e−4，按原始系数尺度，训练前固定）。该子集没有可估计的经验均值；全零、近零、首步梯度由结构夹具覆盖。共同 origin 中误差最大的 8 个占信号系数误差的 {tail.loc['signal','share']:.2%}、观测 MSE 的 {tail.loc['mse','share']:.2%}，两项各自排序。[误差尾部](tails.csv)

### 哪些组件减少了观测误差

energy 为组件预测能量除以 HC。gain 为真实标签上的后验收益 G_k，negative 为该槽使单个 origin 的平方误差增大的比例。评分逐 origin 校验 ΣG_k 等于基模误差减最终误差。六个组件在均值上都获益，同一槽也存在负收益窗口。此量不能用于推理时选择组件。

{table(parts.reset_index())}

[所有 seed 和组件](components.csv)

### 失败条件的事后检查

仅在 fit 窗口交换输入中承载两个不同残差信号的历史通道，保持 B、目标通道和路由不变。核对原窗口的信号公式后，在相同 U 上计算交换需要的系数变化；下表对比模型变化与所需变化的整体范数比和夹角余弦。交换本身未用于训练或选 checkpoint。

{table(swaps)}

对应的 aligned_mlp 三个响应范数比在 0.978–1.014 之间，余弦均超过 0.995。完整模型对通道角色交换响应偏弱，阶段 A 与 B 的表现相近。编码器将多个输入通道压成每目标一个共享混合，再读取历史；此处的证据支持检查这个聚合环节。单独改变聚合器的受控实验仍待进行，当前观察无法唯一归因到某层或排除优化预算影响。[训练集角色交换诊断](fit_role_swap.csv)

## 结构、成本与验证

独立编码器采用左侧复制补齐的长度 8 patch，经共享线性投影及两层宽 32 的三邻域残差 GELU 块。各目标从可学习的通道混合与自己的 token 形成记忆，未来 query 读取带 key 的历史。query 用 B、B−最近目标、基模差分（第一步为零）、h/H 及八个连续余弦特征。输出 Z 每位置宽 32。初始标量场投影得到 a₀。两个交互块各使用 16 个向量特征、24 维不变量描述。无固定槽号 embedding。每块在当前组件坐标下构造 V_k，并由描述对产生边概率和可正可负的 gate；生成使用 Q_kᵀ 对条件时间标量场投影。再次计算最终描述后集合平均产生每目标的径向标量。所有修正在共同 R 维中组合，再用 U 重建。[实际执行图](architecture.md) · [模型源码](../oci_net.py)

给定有效列联合正交，重建保证每槽归属和跨槽时间输出正交；旋转组件内坐标或重排槽不会改变时间域结果。完整载体满足 Σ_h q_h q_hᵀ=I，仅说明载体张成该槽。全空状态返回 B。阶段 B 锁定 encoder 和初始头的参数与模式，末层置零使修正从零开始。实现直接优化观测系数平方误差；有效锚点上的径向和切向平方误差与联合平方误差相加一致。没有余弦辅助损失。可选阶段 C 打开全部梯度并直接优化最终输出 MSE，在 smoke 中执行，未进入主比较。

成本取三个主 seed 的均值。trainable/frozen 是该阶段 requires_grad 标记的参数数量，包括近零梯度或退化自边；initial 的冻结数包含实例中未执行的交互层。ridge 为估计的标量数量。seconds 含预热、训练、验证和选中权重导出；共享预热在每个依赖臂的独立成本中计一次。归档几何导出、输入缓存和评分时间另计，未混入优化耗时。batch64_ms 在同一 GPU 上记录，包含固定路由、已缓存 B、eager 预测，预热 3 次，后续 12 次同步取中位数，再对 seed 平均。设备和 PyTorch 版本在训练回执中。

{table(cost.reset_index())}

逐轮 fit/select 记录在每个 runs/<seed>/<arm>/training.json，计数不包含被冻结的基模和无可训练参数的几何。若看验证最优轮次，原始直接坐标 MLP 在 46–48/48 仍有改善，部分预热或消融在 24/24 达到最低；有限预算结果不能外推收敛性能。历史训练另有 2400 步读出优化及上游成本，见归档比较。[训练与成本](costs.csv) · [时延原始记录](latency.csv) · [历史成本](../reports_independence/training.csv)

7 项新测试覆盖联合几何、逐槽投影与加和、随机换基和置换、混合空槽与无列样本、R=1 和多个 rank-1、H=73 多目标、联合误差恒等式、全零锚点首步生成梯度、近零回退、推理输入签名和冻结后训练三步的逐位检查。随机种子 9127；主要结构验证用 CPU float64（atol=1e−10、rtol=1e−9），另用 float32 检验零初值梯度与 checkpoint 回放。最初采用跨阶段位相等检查时出现 2.22e−16 的 CPU 浮点差异；分开验证零修正逐位相等、跨模式数值相等及 B 阶段锚点逐位不变。归档相关测试 9 项及 4 个子测试通过。评分初次在开发集复算中读取缺失的 dot 列失败，已改为从向量计算，修复后从已锁定权重完成评分。全部计划内主拟合成功。[结构测试](structural-tests.txt) · [归档回归测试](legacy-tests.txt)

## 真实基模边界与下一步

在 {sum(v['status']=='forward_ok' for v in native)} 个已有真实缓存组合上校验了基模 checkpoint、历史序列和 fit 预测缓存的 SHA，在最早两个校准 origin 用各自原生标准化输入、现有有效联合基执行未训练 OCI-Net 的多目标前向与逐槽重建。涵盖 ETTh1 上 DLinear 的 H=96、192、336，PatchTST、OLinear 的 H=96，以及 Weather 上 DLinear、OLinear 的 H=96。缺失几何或缓存的组合列在记录中。此检查未读取对应窗口未来标签，没有真实数据 OCI-Net MSE/MAE 或跨基模迁移结论。[真实接口记录](native_interface.json)

**当前决策是保留固定几何。** 简单岭回归接近固定空间先知，时间对齐的 MLP 以近等参数显著超过 OCI-Net。在该条件任务上，优先用可区分通道角色的历史表示与冻结特征 MLP 比较，再检验独立交互是否还有增量价值。正式真实数据拟合、动态空间端到端学习均按机制验证条件暂缓；若开启动态 U，应对完整联合基约束正交，并用包含空间外误差的最终预测 MSE 训练。下一轮应使用另行冻结的确认集，本轮测试集已成为开发证据。[复现入口](reproduce.md)
"""
    (ROOT/"README.md").write_text(text,encoding="utf-8")


if __name__=="__main__":
    main()

