# 连续收缩与跨月匹配的实现和复算

[协议](protocol.json) · [原方法](../reports_gain/reproduce.md) · [数据来源与缺测](data/README.md) · [推理 API](runtime.md) · [上界推导](ceiling.md)

## 时间边界

在主分支 `5c73e93cf3daab7dd29260aae0279d6edabcf53b` 和工作区已完成的 gain-bank-v1 实验上独立新增 `gain-soft-v2`。继续固定 Weather DLinear 原权重、训练标准化、目标列、L=336 和 H=96。2023 年 1–12 月按站点时钟滚动。历史输入可跨段，训练、校准和评分的 96 步标签均完整落在各自时段。含缺测或时间中断的窗口不纳入，首个新档目标不早于 1 月 1 日 00:10。按当月开始时已经可见的信息决策。

每月开始日记作 M。用 [M−35 天,M−14 天) 内均匀抽取的 384 个窗口拟合原[候选网络](../reports_gain/heads.md)。岭、MLP、TCN 只读各自目标的 X、B。四种岭强度解是确定的，每月跨 seed 去重保存。神经头按三个 seed 重新初始化，分别跑 6 轮，每轮 24 步，保留最后一轮。所有方案使用同一批当月权重。冻结基模没有重训或重新调参。

最后 14 天按时钟切成四个 84 小时段 p0–p3，完整段各有 409 个高度重叠的起点。旧四组岭另按原方案使用 p0 与 p1 所在一周内的 256 个均匀起点。滚动实验中，后面月份可以使用已经发生的早期观测。各月模型、匹配与强度先统一锁定，再计算评价分数。没有用评价结果改写预测策略。

## 从开关到连续修正

保留 v1 的低频旋转和较高频分组，分别对每月和每个目标计算。低频 0–7 在联合空间内按旧时段收益矩阵优化，较高频保留全部 8–95 方向及其父带。主对照在同一组边界上改变预测器与修正强度，保留之前分给零动作的组供重新匹配。月内分组、匹配和缩放固定。每个起点的实际系数由专家根据 X、B 预测。固定分组对照采用 0、1、2、3–7、8–15、16–31、32–95 七组。

对一个组、一个专家，令 a 和 p 是实际残差与预测残差在该组中的系数。各校准段计算

\[
c=\operatorname{mean}_i\langle a_i,p_i\rangle/H,\quad
v=\operatorname{mean}_i\|p_i\|^2/H,\quad d=2c-v .
\]

强度 s 的平均 MSE 改善为

\[
G(s)=s d+s(1-s)v,\qquad
s^*=\operatorname{clip}_{[0,1]}\frac{d+v}{2v}.
\]

v 极小时返回零。所有统计量都按完整预测长度 H 归一化。重建使用 B 加所有组的缩放后修正，组内使用一个共同标量。不同组正交，平方误差收益可直接相加。MAE 单独计算。闭式解只保证加权历史风险下给定专家的最优缩放，并不保证未来有效。

- **支持量**。每段用全部合法起点估计矩阵。为避免把重叠窗口当成独立证据，按结束时间贪心计算最多可取的互不重叠标签窗口数 b，作为该段权重。完整段权重为 5，空段为 0。它只近似表示支持量，不能消除所有时间相关性。
- **历史借用**。较早三个预测月各用当时自己的已拟合专家，在其训练之后的 p0–p3 上生成样本外统计量。按 b 和月龄系数 1、0.7、0.49 相乘加权。历史总权重最多为 5，超过时同比缩小。2023 年初所需的 2022 年 10–12 月权重复用原训练锁，重新计算这些月的校准矩阵。没有使用旧评价月的事后最优动作。
- **坐标对齐**。保存标准 DCT 坐标下的收益矩阵 D 与预测能量矩阵 V。对本月组投影 P，计算 d=tr(PD)、v=tr(PV)。即使月份间的槽位、方向或组数改变，之前的证据仍可投到当前分组。假设相同候选类型在近几个月间有一定延续性，具体权重随月变化。
- **选择与校准**。前三段加历史用于比较每个专家在最佳收缩下的收益 G(s*)，每组取最大值，平局按预设顺序优先零动作。再合入第四段，固定已选专家，重新计算最终 s。第四段能连续改变强度。缺少它时按其余可用证据决定。所有校准证据都为空时，主方案仍可借历史，连历史也没有时退回基模。历史只用于选型和缩放，不重估原分组。
- **高频**。低频和高频都执行以上规则。高频只需 D 与 V 的对角项。若多个组匹配到同一专家，仍可分别取不同强度，保留各自的 K、秩和归属。

## 对照说明

|名称|计算|
|---|---|
|base|冻结 DLinear|
|dynamic、fixed|原动态分组、固定分组，原多时段二元开关|
|no_gate、fixed_no_gate|跳过额外硬开关，仍允许分配时选零动作。fixed_no_gate 是 2022 年最低 MSE 对照|
|legacy_fixed4、ridge_only|更早的四组低频岭、原动态限制为岭和零动作|
|scale_only|保留原专家分配，仅用当月支持量加权并连续缩放|
|scale_prior|保留原分配，加跨月历史后连续缩放|
|soft_local|当月重新匹配和连续缩放，不借历史|
|soft|主方案。动态分组、跨月证据、按收缩收益重新匹配并连续校准|
|soft_fixed|仅换成固定七组，其余使用同一套新规则|
|same_match_binary|保留与 soft 相同的专家，仅将最终强度约束为 0 或 1，按合并的历史收益正负决定|
|binary_match|选型时也按原强度的收益比较，再按合并历史收益二值启用|
|soft_ridge、soft_low|在同一动态分组内限制为岭或零动作；或保留已选分配并关闭高频|
|drop_last、only_first、empty 前缀|分别模拟当月末段缺失、只剩首段、全部缺失。重新计算两边的几何和决策。只屏蔽当前校准，历史先验、训练和评分窗口不变|

模拟缺段仅用于比较退化程度。真实完整时段与模拟缺段使用同一批起点，不能合并增加样本数。另见[2022 年已知缺段月份回顾](historical_missing/README.md)。

## 复算顺序

从仓库根目录运行，依赖原归档的 Weather 训练尺度、2022 年三个月的专家权重、冻结基模与 DLinear 子模块。需 PyTorch、NumPy、pandas、threadpoolctl 和原项目依赖。精确哈希及数值回放可能受运行环境影响。

~~~bat
git submodule update --init vendor/DLinear
python prepare_soft_weather.py
python soft_data.py
python train_soft.py
python select_soft.py
python check_soft_runtime.py
python score_soft.py
python soft_ceiling.py --workers 3
python soft_ceiling.py --check
python summarize_soft.py
python diagnose_soft.py
python capture_soft.py
python report_soft.py
~~~

仅检查归档结果时，从 `python soft_ceiling.py --check` 开始，无需重新训练或评分。各锁绑定了上游文件的字节身份。在新副本中完整重训时请分开保存新运行的月份目录和锁，避免与归档混用。历史缺段复算另运行 `python gain_archive.py` 和 `python replay_soft_missing.py`。

- [训练](../train_soft.py)保存每月 ridge.pt、每个 seed 的 heads.pt 及 fit.json 曲线，warm 月直接核验旧权重。[数据与权重锁](training_lock.json)
- [校准](../select_soft.py)保存 calibration.npz，顺序为 p0、p1、p2、p3、旧对照选择周。plans.json.gz 保存正交变换、组列号、动作、强度和策略版本。selection.json 记录历史来源与支持量。[策略锁](policy_lock.json)
- [评分](../score_soft.py)按月保存 origins.csv.gz、groups.csv.gz 和 evaluation_*.npz。最后一类包含当月评价标签的矩阵统计，只能用于事后分析。[评分回执](evaluation.json)
- [兑现分析](../capture_soft.py)用相同连续可行集比较新旧方案。capture.csv 中 within_class 为 False 的行仅作旧分母换算，不能解释成受该上界约束的兑现率。gap.csv 依次允许事后重选强度、专家与分组，分解依赖这一顺序。
