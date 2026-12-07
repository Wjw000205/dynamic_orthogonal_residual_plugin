# 如何区分空间、分组和读出造成的损失

## 审计范围

以本轮 blend-k-v1 完整版 blend 为主，复用原先按任务、时段、seed 训练的专家、基模权重和数据窗口。没有重新训练基模或改变线上默认策略。完整 DCT 时间基有 96 列，与预测长度相同。所有分组无重叠地覆盖这 96 列，关闭动作的列仍计入。任意残差在该联合空间的投影遗漏为零，前提是基正交且使用同一尺度。实际插件受到候选专家、区间内共享决策、时间外推和校准质量的约束。

每个预测起点在 96 步、全部目标通道的原训练标准化尺度上计分。设 y 是真实观测残差在 DCT 坐标中的投影，p 是某个专家对同一组的原始预测，s 是组内共用的标量强度。该组的后验贡献为

\[
G(s)=\mathbb E[2s\langle p,y\rangle-s^2\|p\|^2]/96 .
\]

先在当前评价段的起点间平均，组贡献相加，再在通道与 seed 间平均，跨时段按起点数加权。G 为正表示 MSE 降低。重叠起点和复用观测的 seed 有相关性。所有追加对照均在已经观察过的开发时段上完成，没有独立确认含义。

## 两类实测

[分组对照](partitions.md)固定同一批已拟合专家，改变区间后按相同规则重做专家匹配和强度校准，使用原时钟回放。比较同时包含分组对后续动作的影响。[换基对照](rotation.md)只在前八列内比较坐标方向，保持低频八个秩一组的粒度和高频处理一致。该旋转是以前一套决策算法产生的候选，不能代表所有可能的旋转。

[最近校准收益否决检查](veto_summary.csv)先从已锁定的历史计划读取所选动作在最新校准块的前推收益。若该块有支持且收益严格负，整段将该组置零，其他组完全不变。该规则是在观察失效案例之后提出的，逐组判断没有读取本次评价标签。由于其他组的反馈以原始专家和基模残差计算，关闭该组不会改变其他组的轨迹。利用可加性从已存贡献精确重算 MSE。没有重算这个规则的 MAE，也没有把它部署为默认策略。

## 事后逐项放宽决策

下述比较允许查看真实评价标签，旨在区分限制条件。不能用其数值承诺可实现的泛化收益。每个目标、时段和 seed 分别处理。每组在整段内使用同一套参数。

1. **actual** 复算已部署规则。静态先验 a 与因果在线强度 u(t) 通过单一比例 β 混合，s(t) = a + β[u(t)−a]。
2. **beta** 保持实际组、动作、a 和 u(t)，事后从 [0,1] 中选最好的 β。即使两个端点都太强，β 也不能再缩小。
3. **strength** 固定同一个专家及其 u(t)，允许 s(t) = b + d u(t)，其中 b、d 非负且 b+d≤1。它包含上一步、任意常数强度和关闭。u(t) 的内部先验保持不变。
4. **rematch** 保持分组，候选扩展到关闭、四个岭系数、MLP、TCN。每个候选用同一历史尺度与完整延迟规则单独生成自己的 u(t)，再允许事后选择动作及上一步的强度参数。
5. **split** 把每组放宽到逐列选择动作和参数。保留父组为每个专家算出的在线强度轨迹，让新可行集合包含原集合。这里没有使用拆分后重新计算的反馈，逐列重新校准的实际结果见 partitions。split_scale 是固定实际专家时仅允许逐列选参数相对 strength 的增量。

令 c=E〈p,y〉、h=E[u〈p,y〉]、v=E‖p‖²、w=E[u‖p‖²]、r=E[u²‖p‖²]。第三至五步最大化

\[
(2bc+2dh-b^2v-2bdw-d^2r)/96.
\]

在三角形三条边上解一维二次问题，再检查可行内部驻点。若二次型奇异，最优值可以在边界取得。对近奇异项用相对行列式阈值 1e−13，按 FP64 复算并检查各步单调性。actual 和 beta 与原评分逐组核对。两项测试另用独立数值优化与小规模穷举检查。详见[审计实现](../../audit_blend_geometry.py)和[测试](../../test_blend_geometry_audit.py)。

另一组静态对照在所有区间内只允许单一常数强度及单一专家。固定当前分组、固定七组、保持实际 K 但用动态规划重选连续分界、逐列四种情况下都对评价段取最优。这样可以单独比较边界对候选表达空间的影响。静态参照不能约束随时间变化的在线预测。各项损失差依赖放宽顺序。事后选项越多，吸收不可预测噪声的机会也越多。

## 方向检查

[alignment_by_fold.csv](alignment_by_fold.csv)将 ETTh1 的负贡献区分为时间平均内积非正、内积为正但修正能量超过两倍内积两类。这里使用的是已执行修正。前一类在保留方向和时间轨迹、只允许一个整段非负乘数时，最好关闭。后一类可通过缩小强度得到正收益。该结论不约束可以逐起点改变方向或强度的另一种模型。mean_gain 用时段平均修正与时段平均目标计算，centered_gain 为去均值后的剩余项。二者之和等于实际收益。alignment 为将全部起点和组内坐标拼接后的余弦，未去均值。

[risk_ladder.csv](risk_ladder.csv)中的 channel 行按单个通道计分，换算为总体贡献需再除通道数。各任务的 *_groups.csv.gz 保存组级放宽结果，*_columns.csv.gz 保存原 DCT 逐列贡献，*_static.csv.gz 保存同 K 静态事后最优边界。分界为右开端点。组级表只在本目标的当前时段和 seed 下有定义，不能用槽号跨月份对齐。

## 复现

在保留本轮训练制品和原始依赖的工作副本，按[本轮说明](../reproduce.md)准备环境。在仓库根目录运行以下 CMD 命令。会写入本诊断目录的派生结果。

~~~bat
set TASKS=ETTh1_DLinear_96 ETTh1_OLinear_96 ETTh1_PatchTST_96 weather_DLinear_96 weather_OLinear_96
python audit_blend_cases.py
python audit_blend_geometry.py %TASKS% --summarize
python audit_blend_alignment.py
python audit_blend_recent.py
python audit_blend_partitions.py %TASKS%
python audit_blend_partitions.py --summarize %TASKS%
python audit_blend_rotation.py %TASKS%
python audit_blend_rotation.py --summarize %TASKS%
python plot_blend_geometry.py
python -m pytest -q test_blend_geometry_audit.py
python verify_blend_geometry.py
~~~
