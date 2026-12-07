# 专家重训与原方案重建

[训练程序](../train_blend.py)沿用原来五项任务的原生配置、权重、训练尺度和时间轴。在每个任务、时段和 seed 下重新拟合专家、重新计算校准矩阵。三种基模的网络参数冻结。Weather DLinear 用原权重和历史现场推理，另外四项使用逐起点缓存。原生预测和尺度核验见 [Weather DLinear](../reports_online/data/README.md)、[Weather OLinear](../reports_cross/weather.md) 和 [ETTh1](../reports_cross/ett.md)。

## 窗口和信息范围

- ETTh1 的三个基模均评价官方测试之后的 3,020 小时，分成 4 个连续的 755 小时段。每段 660 个起点，每项合计 2,640 个。另有 2 段仅作历史预热。每次拟合用校准前的 480 小时，校准用紧接评价段之前的四段各 192 小时。已结束的官方测试期观测可用于后续拟合。
- Weather 的两个基模共用 2025 年 12 个评价月和 46,961 个起点。2024 年 10–12 月仅用于预热。月前 21 天拟合窗口结束后，使用月前最后 14 天的四个 84 小时校准段。缺失值和时间边界处理与上轮一致。
- 插件输入历史长度均为 336，OLinear 自身使用最后 96 步，其余基模读取 336 步。预测长度均为 96。每个入选窗口的未来标签完整落在对应区间。滚动到后续时段时可以使用此前已到达的观测。同一任务、时段和 seed 下所有方法接收同一专家池。
- 这些评价时段此前已被观察。前轮评价结果只用于提出本轮研究问题和回放后的数值核对。训练和选择不得使用待评分时段的未来标签。在线反馈必须在完整 96 步观测到达后使用。不同历史拟合可共享部分早期观测。

## 训练与归档

每次取 384 个训练窗口，目标为观测残差 Y−B。四个逐通道岭回归器的正则系数为 100、10、1、0.1。MLP 与 TCN 跨通道共享网络，分别用 AdamW，学习率 0.001，权重衰减 0.0001，梯度范数上限 1。每批 16 个样本，每个网络训练 6 轮、144 步，固定最后一轮。另有关闭动作。[模型实现](../cross_heads.py) · [时间轴绑定](../blend_data.py)

各任务 training_lock.json 覆盖代码、输入文件、原始日历、权重、历史参照和回执。每个时段 windows.json 记录实际起点。三个 seed 各自重新拟合确定性岭回归，逐张量比较后共用一份 ridge.pt。各 seed 目录保留 heads.pt、fit.json 和 calibration.npz。回执包含训练曲线、优化器、种子、训练耗时、权重及输入身份。矩阵的前四槽为有效校准记录，第五槽为旧格式兼容的空槽。

拟合完成后，[审计程序](../verify_blend_training.py)逐项复算相对上轮 reports_k 的权重、校准矩阵和支持数差异，核对时序与训练预算。详见 [逐次训练](training_by_fit.csv)、[任务汇总](training_summary.csv) 和 [核验回执](training_check.json)。计时仅统计训练与校准矩阵生成函数内部耗时，未含进程启动、准备数据、策略拟合和评分。

## 实际重训与数值核对

在 Windows 的 my_fram 环境、PyTorch 2.5.1+cu121、cuda:0 完成 144 次完整专家池训练。108 次对应评价段，36 次为历史预热。累计函数内训练 176.51 秒，校准矩阵生成 23.78 秒。相对 reports_k 归档，所有岭参数、标准化统计、MLP 参数和这两类专家的校准统计逐值一致。TCN 有小幅浮点差异，不能假定离散匹配或分界选择完全不变，因此旧方法也使用本轮新权重重建。

|任务|拟合次数|其中预热|训练秒数|TCN 参数最大绝对差|TCN 校准矩阵最大绝对差|
|---|---:|---:|---:|---:|---:|
|ETTh1 DLinear|18|6|20.86|4.40×10⁻⁵|1.12×10⁻⁵ 以下|
|ETTh1 OLinear|18|6|20.55|2.05×10⁻⁵ 以下|1.05×10⁻⁵ 以下|
|ETTh1 PatchTST|18|6|20.60|2.74×10⁻⁵ 以下|1.12×10⁻⁵ 以下|
|Weather DLinear|45|9|51.84|1.06×10⁻⁵ 以下|5.41×10⁻⁶ 以下|
|Weather OLinear|45|9|62.66|7.78×10⁻⁶ 以下|1.71×10⁻⁶ 以下|

## 原方案的同权重对照

[对照程序](../replay_blend_controls.py)在本轮权重和校准矩阵上调用[已归档决策规则](../replay_k_controls.py)，逐任务重新锁定全部初始动作并回放。旧策略沿用 2023 年 Weather 上拟合的衰减参数。历史权重与矩阵只在本轮各次拟合完成后参与数值核对。旧损失只在本轮相应任务完成评分后用于配对比对。所有正式比较都使用重训后的实测损失。

|方案|原始规则|
|---|---|
|base|冻结基模|
|online|原动态正交分组、混合候选，低频在线|
|online_ridge|沿用动态分组，最终匹配限岭，低频在线|
|cal_ridge|与 online_ridge 共用段初动作，强度整段固定|
|ridge_constant|原限岭分组和匹配，按归档常数衰减|
|online_fixed_matched|固定七组，混合候选，沿用动态混合的衰减|
|online_fixed_ridge|固定七组，最终匹配限岭|
|free|全自由连续七组，限岭，前四组在线|

每任务保存控制计划锁 control_selection.json、各时段各 seed 的 controls.json.gz、逐起点配对误差 controls.csv.gz、归档比对 control_replay.csv 和总回执 controls.json。旧在线方案和本轮可能同时改变初始分组、校准数据的使用方式和强度估计。新机制的归因需以同分组的单项消融为依据。

[逐项核对](control_parity.csv)已覆盖每个任务的八个参照、三个 seed 和所有起点。全期均值相对上轮的最大绝对差小于 3.13×10⁻⁸ MSE、8.38×10⁻⁹ MAE。逐起点最大绝对差小于 7.40×10⁻⁶ MSE、1.94×10⁻⁶ MAE。此处核对仅说明重建与旧分数接近，方法增益见本轮配对实测。[核查程序](../verify_blend_controls.py) · [对照核验回执](control_check.json)

## 命令

在仓库根目录使用已安装依赖的 Python。Windows CMD 可逐行执行。重建需保留上游原始档、基模、缓存、源代码和完整 reports_k。要独立重训，在工作副本使用新的 reports_blend 输出目录，保留协议和说明。若已有有效训练回执，程序会验证后复用。

~~~bat
set TASKS=ETTh1_DLinear_96 ETTh1_OLinear_96 ETTh1_PatchTST_96 weather_DLinear_96 weather_OLinear_96
python train_blend.py %TASKS%
python verify_blend_training.py --save
python replay_blend_controls.py %TASKS%
python verify_blend_controls.py --save
python verify_blend_training.py
python verify_blend_controls.py
~~~
