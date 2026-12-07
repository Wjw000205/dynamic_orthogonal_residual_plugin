# 五项任务的专家重训与上一轮对照

## 数据和训练

本轮重新拟合所有任务、全部评价段和预热段的专家池。三种基模沿用原生权重、通道顺序和训练尺度。四项任务读取已核验的历史原生预测缓存。Weather DLinear 另用原生权重在线重算。OLinear 自身读取 96 步，DLinear 与 PatchTST 读取 336 步，所有插件读取同一长度的 336 步历史和 96 步基模预测。更换基模的比较保留这些原生差异。见 [ETTh1 输入核验](../reports_cross/ett.md)、[Weather OLinear 核验](../reports_cross/weather.md) 和 [Weather DLinear 数据](../reports_online/data/README.md)。

- ETTh1 的官方测试之后余段分成 4 个连续的 755 小时评价段，每段 660 个起点。另有 2 个预热段。每次用段前 768 小时作为四期校准，其之前的 480 小时提供拟合窗口。最早拟合标签晚于原生训练与选择边界。
- Weather 的评价段为 2025 年 12 个月，预热段为 2024 年 10–12 月。使用段前 14 天作为四期校准，其之前 21 天的完整窗口用于拟合。前序天气实验已观察这些时段。完整标签不得跨越对应区间。
- 每一段的三个 seed 为 2027、2028、2029。每次使用 384 个拟合窗口和观测残差 Y−B。四种逐通道岭回归分别使用正则 100、10、1、0.1。MLP 和 TCN 各执行 144 次 AdamW 更新，批量 16、学习率 0.001、权重衰减 0.0001、梯度范数上限 1，固定第 6 轮。另有关闭动作。新旧策略共享本轮同一份专家池。
- 每个任务、段和 seed 都执行完整拟合。岭结果在同段不同 seed 间逐张量检查相同，只存一份。校准矩阵使用已拟合预测和相应时段的真实标签生成。前四槽为实际使用的 p0–p3。保留的第五个历史兼容槽置零，没有任何策略使用该槽。逐期支持按其中可容纳的不重叠完整标签窗口个数计算。
- 时钟统一指第一步目标。相应旧在线策略在第 s 个起点的标签最早于 s+96 可用。比较同一批评价起点，跨期状态和校准历史均按原规则推进。回放沿用决策时刻之前已经到达的观测。

[统一数据入口](../k_data.py) · [专家训练](../train_k.py) · [跨通道数的专家实现](../cross_heads.py) · [重训核验](../verify_training_k.py) · [全部训练回执汇总](training_by_fit.csv) · [逐任务最大差](training_summary.csv)

## 旧策略如何配对

[对照回放程序](../replay_k_controls.py)重新读取本轮拟合的权重和校准矩阵，使用 2023 年 Weather 历史拟合的强度参数，重建此前的动态旋转、专家匹配和初始强度。先锁定所有段初策略，再按起点评价。既有分数仅用于评价完成后的核对。每个任务保留 control_selection.json、逐段逐 seed 的 controls.json.gz、每段 controls.csv.gz、逐方案新旧误差差异 control_replay.csv 和 controls.json。主要比较必须使用本轮配对分数。

|对照|规则|
|---|---|
|base|冻结原生模型|
|online|原动态旋转分组、混合专家、前八列在线更新|
|online_ridge|沿用原动态分组，匹配仅限岭和关闭，前八列在线更新|
|cal_ridge|与 online_ridge 同分组、同段初强度，全段静态|
|ridge_constant|原限岭匹配，使用历史统一乘数，全段静态|
|online_fixed_matched|固定七组，混合专家，初始校准与原动态混合匹配|
|online_fixed_ridge|固定七组，限岭，初始校准与原动态限岭匹配|
|free|此前全自由连续七组，前四组在线更新，后三组静态，限岭|

前次全自由分界与固定七组限岭都由确定性岭回归决定，三个 seed 共享相同预测。原动态限岭的分组仍依赖神经专家，可能随 seed 改变。旧策略中的“固定”与本轮使用新匹配、新在线判断的固定组消融需要分别报告。

首次对照重建在第一批评分前因 Windows 默认整数宽度无法用于 PyTorch gather 而中止，已显式改为 int64 并重跑。保留 ETTh1 DLinear 当时的 control_selection_failed_index_dtype.json 供追溯。修正没有涉及训练或策略选择。

## 复现

从仓库根目录执行。已有回执时核验并复用，完整重训应在保留上游依赖的独立副本中执行。需要原始任务目录、上游缓存、前轮 Weather 和跨任务结果。检查代码按仓库相对路径、原文件字节和任务时钟绑定制品。

~~~bat
python train_k.py ETTh1_DLinear_96 ETTh1_OLinear_96 ETTh1_PatchTST_96 weather_DLinear_96 weather_OLinear_96
python verify_training_k.py --save
python verify_training_k.py
python replay_k_controls.py ETTh1_DLinear_96 ETTh1_OLinear_96 ETTh1_PatchTST_96 weather_DLinear_96 weather_OLinear_96
~~~

每个任务的 training_lock.json 覆盖源码、数据、原始窗口、权重、校准矩阵和训练回执。native.json 标识基模和原生输入。每份 fit.json 记录学习曲线、更新数、初始化及顺序种子、硬件、耗时、历史制品身份和数值差异。计时仅为 fit 与校准矩阵生成函数内的累计秒数，未覆盖原生推理准备、计划选择、评分和进程启动。

## 实际核验结果

完成 144 次实训，其中 36 次用于预热，108 次直接对应评价段。五项任务的训练锁均通过校验。累计拟合计时 204.62 秒，生成四期校准统计 28.22 秒。环境为 Windows、PyTorch 2.5.1+cu121、cuda:0。

|任务|拟合次数|预热次数|拟合秒数|TCN 权重最大绝对差|TCN 四期矩阵最大绝对差|
|---|---:|---:|---:|---:|---:|
|ETTh1 DLinear|18|6|23.55|2.72×10⁻⁵|7.80×10⁻⁶|
|ETTh1 OLinear|18|6|20.43|2.91×10⁻⁵|9.65×10⁻⁶|
|ETTh1 PatchTST|18|6|23.74|2.85×10⁻⁵|1.88×10⁻⁵|
|Weather DLinear|45|9|60.66|3.01×10⁻⁵|3.80×10⁻⁶|
|Weather OLinear|45|9|76.25|8.63×10⁻⁶|2.06×10⁻⁶|

所有拟合的岭回归、标准化参数和 MLP 权重与原归档逐值一致。对应四期矩阵和支持数也完全相同。相同初始化与采样顺序下，TCN 有微小浮点差异，尚未单独定位到具体底层算子。矩阵微小差异也可能改变离散分组，故全部旧对照按新权重重新构建。完整核验见[训练检查回执](training_check.json)。

五项任务的全部八种对照均已完成配对回放。基模、固定七组限岭和全自由连续七组的逐起点 MSE 与原归档差异均小于 1.78×10⁻¹⁵。计入所有混合和动态对照后，逐起点最大绝对差为 MSE 5.62×10⁻⁶ 以下、MAE 7.71×10⁻⁶ 以下。按任务与方案汇总，平均 MSE 的最大差小于 1.02×10⁻⁸。

[ETTh1 DLinear](ETTh1_DLinear_96/control_replay.csv) · [ETTh1 OLinear](ETTh1_OLinear_96/control_replay.csv) · [ETTh1 PatchTST](ETTh1_PatchTST_96/control_replay.csv) · [Weather DLinear](weather_DLinear_96/control_replay.csv) · [Weather OLinear](weather_OLinear_96/control_replay.csv)
