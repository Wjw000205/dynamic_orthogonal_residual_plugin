# 多时段收益矩阵的训练、分解与复算

版本 `gain-bank-v1`。从 main `5c73e93cf3daab7dd29260aae0279d6edabcf53b` 和本地已有 Weather、低频与上界实验继续。原模型和结果保持原路径。新模型按月、按目标通道更新分解。月内系数由当前历史 X 和冻结预测 B 决定，方向、匹配和开关在下次校准前固定。没有训练逐样本旋转，也没有假设同一套权重可以跨基模或数据集使用。

## 数据与时间边界

见[固定协议](protocol.json)、[来源与缺测处理](data/README.md)、[基模和数据哈希](timeline.json)。沿用原 DLinear 权重、原训练尺度、全部 21 个目标，L=336、H=96。补齐缺失时钟格，仅用历史及全部未来标签都有效的起点。2022 年从 1 月 1 日 00:10 的新档开始。较早月份的已发生标签会成为随后月份的历史，任何决策都不能访问其对应评价月的未来标签。

以预测月首日 M 为界，每折均从 [M−35天,M−14天) 均匀抽取 384 个有效起点实训。旧对照使用 [M−14天,M−7天) 的 256 个选择起点，与上次完全相同。新策略将 [M−14天,M) 按站点时钟分成四个连续 84 小时段，保留每段内全部有效起点，96 步标签必须完整落在段内。相邻起点高度相关。空段记零证据，不用更晚数据补齐。月份目录的 windows.json 记录所有起点，以 1970 年起算的 10 分钟整数格表示。原数据范围、预测窗口及切分在[时间线代码](../gain_data.py)中检查。

## 收益矩阵与分解

[专家库](heads.md)提供零输出、四个不同正则强度的岭回归、独立 MLP 和 TCN。七个候选都输出正交 DCT-II 坐标。专家先用历史 fit 拟合完整残差，再将各自输出投影到分配的子空间。分解后没有额外反向微调。匹配到同一网络的不同组可复用一次前向。所有对照中的神经随机性来自 2027、2028、2029 三个训练 seed，岭结果对 seed 相同。

对每个目标、每个校准段 t、候选 j，以列向量 a 记观测残差系数，p 记该候选的系数。低频为索引 0–7，H 保持 96。计算

\[
D_{tj}=\operatorname{mean}_{i\in t}(a_i p_{ij}^{T}+p_{ij}a_i^{T}-p_{ij}p_{ij}^{T})/H.
\]

对正交投影 P，采用 Pp 相对不修正的观测 MSE 改善恰为 tr(PD)。互相正交的各组贡献可加，最后在目标通道上等权平均。该恒等式只对平方误差成立。

取前三段等权均值 M，各候选独立计算

\[
S=M-0.35\Big[\operatorname{mean}_{t=1}^3(D_t-M)^2\Big]^{1/2},
\qquad F=(S+\operatorname{diag}(\operatorname{diag}S))/2 .
\]

平方为矩阵乘法，方根为对称半正定平方根。第一项惩罚不同时段的收益波动，第二步将非对角元素减半，向 DCT 轴收缩。两项都是预设启发式，不能解释成跨期置信下界。收缩依赖指定的 DCT 参考系。

- 低频从原坐标及固定随机初值出发。每次取两个动作已占据的联合空间，在其中对两者 F 之差做特征分解，按正负特征方向重分配。允许一方获得零秩。重复两两更新与逐方向重选，取目标最高的可行解，不保证多候选全局最优。算法复用[原数值求解器](../audit_rotation_bound.py)。
- 高于索引 7 的部分全部保留。分为 8–15、16–31、32–95 三个父频带；每列用同样的标量均值减 0.35 倍总体标准差独立选动作，不旋转高频。相同父带内同动作列合并。不同频带绝不重叠。该设计允许非连续频率归在同一组。
- 每个目标分别记录几何组数 K、各组秩、匹配的动作和开关。K 包括分给零动作的非空组。完整框架秩始终为 96，实际启用的总秩可降到 0。低频同动作方向合并，组数与秩随历史估计变化。未强制等能量或固定组数。
- 对每组重新用未惩罚的原始收益计算四段贡献。前三段均值为正、至少两段为正且独立的第四段为正才执行。零动作永远关闭。第四段不参与几何或动作选择。门控只乘系数，最后用正交基重建，加回 B。
- 所有输入按原基模尺度。没有使用合成均值或未来真实残差作为推理特征。按月重训和校准使用了冻结基模训练截止之后的额外观测标签，需将这些标签的可用性计入部署条件。

## 主要对照与可归因范围

|名称|与主模型的关系|
|---|---|
|base|冻结 DLinear|
|legacy_fixed4|此前最佳四组 DCT 岭，低频 0、1、2、3–7；每组用原选择周选正则与是否启用|
|legacy_semantic、legacy_high|上次水平、趋势、曲率、其他低频的岭方案，后者增加固定三个较高频带|
|legacy_joint、legacy_rotation|原选择周低频整体岭、按该周估计收益旋转的岭|
|legacy_tcn|原秩 2–3 水平与形状双头 TCN，独立重训并用原选择周选轮|
|fixed|相同新候选、四段数据、稳定化和门控，固定四个低频组和三个较高频组|
|fixed_low_fine_high|仅固定低频四组，高频与 dynamic 完全相同|
|diagonal|低频也逐 DCT 列匹配，相同动作合并，不做旋转|
|single|第三段原始矩阵选方向与动作，门控仍用四段。与 no_gate 对照时应同时去掉门控|
|single_no_gate、mean_no_gate|均不做稳定化与额外开关，分别用第三段、前三段平均收益，隔离历史跨度|
|no_penalty|三段均值直接分解，仍保留最终开关|
|no_gate、fixed_no_gate|各自跳过稳定性开关，零动作仍不执行|
|low_only、high_only|从完整策略中只保留对应频段，不改变另一侧的选择|
|ridge_only、ridge_low|候选限于零和四种岭，后者再限于低频，用于和旧上界对齐|
|fixed_low、low_no_gate、fixed_low_no_gate|控制低频分组和开关的补充对照|

历史最佳与主模型之间同时改变了候选、校准时段和几何，因而重点参考同条件对照 fixed、fixed_low_fine_high、diagonal。所有候选由同一份拟合复用，未用未执行的参数补预算。使用多个神经 seed 不增加独立起点数。

## 运行顺序

在仓库根目录，使用有 PyTorch、NumPy、pandas、threadpoolctl 的项目环境及固定 DLinear 子模块。原 checkpoint、原配置、尺度、角色编码器与 2021 年数据来自先前实验。新结果依赖这些本地归档。归档已存在时，训练和选择入口核对回执后复用。完整重训应在另一个工作副本中以空的月份输出及新锁开始，保留原协议和数据。不要把新训练结果与历史锁混用。

~~~bat
git submodule update --init vendor/DLinear
python prepare_gain_weather.py
python gain_data.py
python train_gain.py
python gain_tcn_reference.py train
python select_gain.py
python check_gain.py
python score_gain.py
python gain_tcn_reference.py score --main-lock reports_gain/policy_lock.json
python gain_ceiling.py
python gain_ceiling.py --check
python summarize_gain.py
python diagnose_gain.py
python report_gain.py
python benchmark_gain.py
~~~

只需复核已归档结果时，先执行 `python gain_archive.py` 将 [分片](panel_parts/index.json) 还原为逐起点 origins.csv.gz，并与 evaluation.json 中的 SHA-256 比对。随后从 `python gain_ceiling.py --check` 开始即可，不必重训、重打分。原始压缩面板超过单个 Git 文件的常用限制，工作区保留完整文件，版本管理使用分片。重新评分若生成不同的字节版本，应在新输出副本中重算对应证书、汇总并用 `python gain_archive.py --pack` 更新分片。不要混用不同评分回执。

收益差距由 `diagnose_gain.py` 按开关、匹配、分组顺序计算。先把已选但后来关闭的方向也纳入候选，每组根据评价月实际平均贡献决定是否开启。再固定相同组边界，允许在各组重新选择所有候选，包括原本分给零动作的组。最后允许完整的低频旋转与高频逐列选择。三个步骤只用于解释剩余风险。

[训练](../train_gain.py)保存每月共享岭权重 ridge.pt，各 seed 神经头 heads.pt、输入身份和曲线 fit.json。[选择](../select_gain.py)保存每段矩阵 calibration.npz、组和证据 plans.json.gz。[推理](runtime.md)只需对应月份模型包和合法输入。[评分](../score_gain.py)逐起点计算 MSE、MAE、去雨量敏感性及各分量贡献，另存评价矩阵用于[上界](ceiling.md)。评价矩阵不得进入预测路径。

训练锁、策略锁、评分哈希为本地内容校验。严格按时间在每折内隔离训练、选择与评价。后面折可复用早期月份的历史观测，所有月度策略锁定后才计算正式评价分数。这里的多时段自适应是按月更新，尚未检验更细粒度的在线更新。
