# 固定正交分组的方向校准、专家匹配和中频预测

[结果与决策](README.md) · [登记协议](protocol.json) · [逐 seed 与逐段表](tables.md)

## 数据与对照

沿用本地 reports_blend 的五项任务及全部评价起点。历史 336 步，预测 96 步，ETTh1 按小时，Weather 按十分钟。基模、原通道顺序、训练尺度、缺段处理和时间坐标不变。不同任务各自训练。每个滚动时段从原 fit 的 384 个已结算窗口重新拟合四个岭、MLP、TCN 和新增中频网络。岭闭式求解，三个神经网络各固定六轮，每轮 24 次更新。初始权重、顺序、损失和每轮曲线见各任务/时段/seed 下的 fit.json。未用评价指标挑选轮数、seed 或阈值。

每个任务的 inputs.json 和 training_lock.json 记录基模或原预测缓存绑定、数据、时间窗口、源码和重训权重身份。继承上一轮按通道、时段和 seed 决定的 DCT 分组。该分组以及两个历史参照的动作和校准参数来自原段前计划，重放时统一使用本轮重新拟合的专家。历史配方无须新增中频网络，比较时多训练一个头的成本归于新方法。实际批量评分为共享缓存计算完整候选库，不能据此宣称各臂部署延迟相同。

|名称|实际变化|
|---|---|
|base|冻结原预测|
|blend|上一轮的跨时段重选及连续融合|
|blend_only|旧匹配及连续融合|
|guard|保持旧匹配，替换方向判断、退出及强度校准|
|rematch|在 guard 上允许原候选之间重新匹配|
|full|主实验，在 rematch 上增加中频候选|
|full_hf|独立消融，仅对跨第 32 列的组拆开两侧决策，再执行相同算法|

主实验逐列断言所有通道的组归属与两套历史计划一致。原高频组各自选择、更新和退出。跨界组仍有一个共同乘数，中频替换只改变第 8–31 列的原始系数，但重估的乘数可能间接影响同组其他列。full_hf 保持联合空间和总秩，跨界组有效决策数会增加。频段编号从零开始。低、中、高分账分别覆盖 [0,8)、[8,32)、[32,96)。这三个统计范围没有取代原 K 个组件。

## 方向与强度

对每个原组和候选，在段前 p0 至 p3 分别计算原预测 p 与观测残差系数 y 的平均内积 C 和预测能量 V。按 min(1,起点数/96) × 0.8^块龄加权。方向先验 D 取 C 的加权均值减 0.35 倍下侧均方根偏差，能量先验 E 取 V 加权均值。下侧偏差只保留低于均值的部分。它是经验惩罚，不能当作统计置信下界。

使用更早的块估计常数强度 a = clip(D/E,0,1)，在 p2、p3 前推比较 2aC−a²V。两个比较块均有支持时才允许换专家。候选自身收益和相对原动作的配对增益都须在扣除 0.5 倍下侧偏差后为正，最近一次配对增益也不能为负。先从原专家中选合格者，再比较加入中频网络的复合候选。p2、p3 用于选择，相关分数不能当作独立评价。数据不足保留原动作，强度另行校准。

预测时仅结算起点 s 满足 s+96≤t 的完整观测。将原预测的内积和能量分别乘以 2^(-(t-s-96)/288)/96，跨已结算起点求和得到 C_live 和 V_live。实际乘数为

~~~text
alpha = clip((1.5 D + C_live) / (1.5 E + V_live), 0, 1)
~~~

分母极小或动作是 off 时归零。允许每组单独退出。选中非零专家时，即使本次退出仍跟踪原预测，后续证据好转可以恢复。off 动作在整段不重新选型。每段重置状态，缺口按真实 tick 老化。该规则判断整组方向在近期是否值得使用，不逐点预知未来符号，也不会把负向预测自动翻转。风险最终按真实输出 MSE 和 MAE 计算。

## 新中频网络

[模型](../direction_heads.py)从历史末 96 步和基模预测各取 24 个余弦与同频正弦投影，得到每通道 96 维输入。正弦仅作输入，重建仍使用原正交 DCT。按 fit 统计量标准化并截断至 ±8。共享 96→48 的 GELU 层后，拼接本通道表示、可训练通道矩阵混合结果和 8 维通道身份嵌入。104→48→24 的读出使用 GELU，末层零初始化，以 3 tanh(z/3) 限制标准化输出，按 fit 统计量反变换。仅拟合中频标准化观测系数平方误差。这项训练目标重调了各系数的相对权重，不能与原网络训练损失数值直接比较。

[策略](../direction_policy.py)在中频候选胜出时，仅替换其覆盖的中频列，组内其他列沿用原先选中的专家。网络只读取 X 和 B，在线校准另接收已经结算的真实标签。

## 统计和额外诊断

每个任务按 origin 等权，三个 seed 等权。先平均同一起点的配对损失差，再在各段连续区间内进行长度 96 的移动块重采样，共 2000 次。短于 192 的片段计入完整点估计，区间仅适用于覆盖部分。区间以现有训练和空间制品为条件，不能囊括重新估计空间、训练或长期漂移的不确定性。稳定性按登记的三个描述性条件判断，另列配对区间。没有多重比较校正。

每组后验收益按全部通道与 96 步归一化，故可相加。mechanism.csv 中 wrong 为实际贡献为负且执行内积非正的损失，over 为其余负贡献的损失，positive 为正贡献之和。选中数按时段、seed、通道和组计数，非独立观测。failure_cases.csv 按上一轮已发现的坏组回看。

额外的 [中频诊断](../probe_direction_middle.py) 在 ETTh1 每个与中频相交的原组强制尝试新候选，仍只从过去估计强度，并核对正式方案在被选和未被选位置分别复现对应预测。forced_static_oracle 单独使用评价段标签给同一原始候选拟合最优非负常数强度，仅供事后定位。没有用诊断结果修改锁定模型。全轮沿用已反复查看的开发数据。

## 复现

在仓库根目录使用原实验环境 my_fram、原始缓存、reports_blend 全套制品和历史诊断。按顺序运行。训练命令会校验并续用已经完成的回执。需要完全重新拟合时，在另一个工作副本保留输入和协议，使用空的任务输出目录。GPU 重训可能有小幅数值漂移。

~~~sh
python -m unittest test_direction_heads test_direction_policy test_summarize_direction test_blend_policy test_blend_runtime test_blend_transfer
python train_direction.py
python direction_study.py select
python direction_study.py score
python summarize_direction.py
python diagnose_direction.py
python probe_direction_middle.py
python check_direction.py
~~~

每个任务的策略先锁定，再取评价样本。plans.json.gz 保存每组边界、候选、校准证据及回退动作。origins.csv.gz 和 groups.csv.gz 分别保存配对损失和实际组贡献。trace.npz 用于抽查在线推理。最初并行调度时 PatchTST 的训练锁尚未生成，选择程序在读取锁时停止。训练完成后已按相同协议重跑该任务的选择，没有丢弃 seed 或修改候选。

## 在线调用

[推理入口](../direction_runtime.py)按一个任务、时段、seed 和策略建立一条时间流。使用与该任务相同的标准化输入和整数时钟。X、B 分别为 [336,C]、[96,C]，也接受首维为 1 的批次。通道列允许重排，必须传入相应名称。Y 是已完整观测的 [96,C] 目标，不能提前送入。每个起点先结算当时可用的历史标签，再预测。

~~~python
from direction_runtime import load_predictor

model = load_predictor("reports_direction/ETTh1_DLinear_96/block01/2027", arm="full")
for tick, X, B, ids, matured in stream:
    for origin, Y, target_ids in matured:
        model.settle(origin, Y, target_ids, available_at=tick)
    out = model.predict(tick, X, B, ids, ids, return_aux=True)
    prediction = out["prediction"]
model.save_state("stream.pt")
~~~

同一制品新建实例后可调用 load_state 恢复。返回的 component_predictions 是实际执行分量，求和后加 B 即为预测。raw_coefficients 为缩放前候选。alpha 和 enabled 按通道与 DCT 列广播。运行时支持 guard、rematch、full 和 full_hf，历史策略仍使用原入口。
