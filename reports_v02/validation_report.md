# v0.2 · ETTh1 开发验证

完成三个基模、三个种子、八组候选/路由配置。表中收益按所有预定种子平均，完整 raw、gated 和每个单元格见 results.csv。状态行数为 {'BLOCKED_INSUFFICIENT_CALIBRATION': 72, 'INSUFFICIENT_BLOCK_SUPPORT': 72, 'OK': 1782}。已观测 ETTh1 test 参与研究设计，不能用作新独立确认。

官方 val 已参与基模选 checkpoint。v0.2 的 P_fit、G_geom、S_select 分别有 1,345、625、625 个完整窗口；G 选空间并评估校准收益，S 兼作候选早停和部署门控，两处均有选择偏差。基模保持冻结。DLinear/OLinear 使用 2,785 个测试窗口，PatchTST 遵循原生尾批规则使用 2,688 个。原始用户数据和上轮 reports 均未写入。

## 旧数值与工程一致性

| model | dynamic_orth | single_cross |
|---|---|---|
| DLinear | 0.5919 | 1.0043 |
| PatchTST | -3.0453 | -0.5868 |
| OLinear | -2.1361 | -1.2677 |
表中单位为 MSE 相对改善百分比。重新执行固定候选、几何和门控后，与旧结果核对 216 个单元格，最大 MSE 差 3.33e-10，最大 MAE 差 1.96e-10。原始矩阵、缓存、原生配置和 checkpoint 按 SHA 校验，基模训练次数为零。v0 合成的保存混淆计数给出多数类纯度 54.04%。

## 覆盖失败与后续收益

下表括号内是在 OOD 窗口上该维对最近中心平方距离的平均贡献，量纲为 P_fit 标准化坐标。距离分解定位了触发因素，不能单凭排序归因于单一特征。

| model | split | OOD | cutoff | features |
|---|---|---|---|---|
| DLinear | geom | 0.9408 | 4.5502 | channel_std_hist_lag1 (10.73), channel_mean_short_long_std_ratio (4.93), channel_mean_hist_lag1 (2.46) |
| DLinear | test | 0.8499 | 4.5502 | channel_std_hist_lag1 (14.39), channel_std_hist_diff_rms (6.90), channel_mean_hist_lag1 (2.56) |
| PatchTST | geom | 0.9616 | 4.4551 | channel_std_hist_lag1 (10.69), channel_mean_short_long_std_ratio (5.17), channel_mean_hist_lag1 (2.65) |
| PatchTST | test | 0.8657 | 4.4551 | channel_std_hist_lag1 (14.55), channel_std_hist_diff_rms (5.39), channel_std_forecast_diff_rms (3.47) |
| OLinear | geom | 0.1584 | 5.2575 | channel_std_forecast_slope (21.39), channel_mean_forecast_slope (19.19), channel_mean_hist_slope (6.00) |
| OLinear | test | 0.2022 | 5.2575 | channel_std_forecast_diff_rms (10.07), channel_std_forecast_std (3.54), channel_std_hist_diff_rms (2.92) |

L=336 的两种模型受历史 lag-1 相关性跨通道离散度等统计漂移影响。在 G 先剔除 OOD 后，两者所有状态都低于 64 窗口。history96 单独改变上下文尺度，C 单独改变 G 计数，测试 OOD 检查在两组中均保留。OLinear 的原生 L 已等于 96。J1 表示一个局部原型加全局回退，其局部估计仍受 OOD 样本范围影响。

### 已观测开发区间的动态部署收益（%）

| router | DLinear | OLinear | PatchTST |
|---|---|---|---|
| J1 | 0.3238 | -3.1116 | -3.1583 |
| J2 | 0.5919 | -1.2141 | -3.0453 |
| combined | 0.4211 | -0.9178 | -0.9782 |
| geom_no_ood_filter | 0.6298 | -2.4012 | -2.7203 |
| history96 | 0.6832 | -2.1361 | -1.4367 |
| identity_cross | 0.2851 | -0.9178 | -2.9284 |
| legacy | 0.5919 | -2.1361 | -3.0453 |
| matched_no_identity | -0.9546 | -0.6266 | -5.4326 |

### 实际局部修正占比

| router | DLinear | OLinear | PatchTST |
|---|---|---|---|
| J1 | 0.5917 | 0.9727 | 0.5547 |
| J2 | 0.0000 | 0.9950 | 0.0000 |
| combined | 0.8773 | 0.7993 | 0.7305 |
| geom_no_ood_filter | 0.1501 | 0.7993 | 0.1344 |
| history96 | 0.8773 | 0.7993 | 0.8715 |
| identity_cross | 0.0000 | 0.7993 | 0.0000 |
| legacy | 0.0000 | 0.7993 | 0.0000 |
| matched_no_identity | 0.0000 | 0.7993 | 0.0000 |

history96 在 DLinear、PatchTST 上确实使局部空间得到执行；相同候选的后续块相对父空间收益也改善，但两者在这些块上的动态绝对收益仍为负。仅去掉 G 的 OOD 过滤时，两者的后续块动态与父空间打平。OLinear 的 C 在后续块比原规则稍好，而开发测试 MSE 更差，未形成跨区间一致证据。

### 仅改变几何拟合数据时的时间留出

lobo 与 later 为动态减同候选父空间的绝对 MSE 收益，正值帮助。later_dynamic 和 later_parent 各自相对零修正。later 用完整目标在留出块之前的窗口拟合；候选固定，早停仍复用后续 S_select，因此这也是诊断。

| model | router | lobo | later | later_dynamic | later_parent |
|---|---|---|---|---|---|
| DLinear | geom_no_ood_filter | 0.000000 | 0.000000 | -0.013521 | -0.013521 |
| DLinear | history96 | 0.000000 | 0.007335 | -0.006186 | -0.013521 |
| DLinear | legacy | 0.000000 | 0.000000 | -0.013521 | -0.013521 |
| OLinear | geom_no_ood_filter | 0.000000 | 0.003725 | -0.043262 | -0.046987 |
| OLinear | history96 | 0.000000 | 0.003383 | -0.043604 | -0.046987 |
| OLinear | legacy | 0.000000 | 0.003383 | -0.043604 | -0.046987 |
| PatchTST | geom_no_ood_filter | 0.000000 | 0.000000 | -0.040334 | -0.040334 |
| PatchTST | history96 | 0.000000 | 0.013090 | -0.027245 | -0.040334 |
| PatchTST | legacy | 0.000000 | 0.000000 | -0.040334 | -0.040334 |

每段 G 有 720 原始步、625 窗口。96 步完整块各只接纳一个完整 H=96 目标，留下 7 个窗口，另 618 个 origin 明列。LOBO 其余 6 窗口达不到 64 的局部支持量，动态与父空间等价。7 < 8，块阈值的数值只描述匹配块集上的经验波动。完整 G 的旧估计另存。没有运行外部确认策略，没有用 S_select 或旧 test 替代 G_confirm。

## 通道角色与 2×2 机制

固定身份交换角色值时，匿名 DeepSets 的 cross 输出对非目标通道交换不变。加入身份后可表达不同响应，同时重排实体和数值仍通过等价测试。旧匿名对称性与交换相容的目标一致，对固定角色目标施加了表达限制。三种子的学习结果与可表达性分开评估。

| true_rank | ideal / learned | ideal / true | learned / learned | learned / true |
|---|---|---|---|---|
| 0 | 0.02270 | 0.02270 | 0.02270 | 0.02270 |
| 1 | 0.08166 | 0.02279 | 0.05454 | 0.05408 |
| 2 | 0.12906 | 0.02285 | 0.08360 | 0.08316 |
| 4 | 0.25264 | 0.02300 | 0.20448 | 0.20291 |

真秩 4 下，理想候选与真状态将误差降至噪声量级。换成学习路由时，近乎所有窗口都能执行局部空间，却未能正确区分状态。实际候选即使配真状态，仍损失大部分可预测信号。两个模块均构成瓶颈。

合成 core 中直接读取 base 符号的分类准确率为 100.0%。仅用 P_fit 状态监督拟合的离线线性 context 探针在独立测试上的准确率为 100.0%，实际无监督路由纯度 55.16%。状态信息在 context 内仍可恢复，欧氏聚类目标没有可靠提取它。探针和真状态仅用于合成诊断。

| view | MSE | reach_cap |
|---|---|---|
| anonymous | 0.20448 | 1.00000 |
| identity | 0.20302 | 1.00000 |
| matched_anonymous | 0.20488 | 1.00000 |

reach_cap 是达到统一 100 轮上限的比例，不能视为收敛证明。附加场景的动态相对同候选全局 MSE 收益如下。

| case | ideal / learned | ideal / true | learned / learned | learned / true |
|---|---|---|---|---|
| hidden | 0.00482 | 0.23767 | 0.00194 | 0.00960 |
| noise_only | -0.00022 | -0.00014 | 0.00026 | 0.00017 |
| single | -0.00215 | 0.23780 | 0.00236 | 0.00323 |
| sparse | 0.00022 | 0.00002 | 0.00323 | 0.00003 |
| symmetric | 0.01558 | 0.15726 | 0.00109 | 0.00175 |

无信号时完整学习系统在学习路由组有 1/3 次打开门控。理想零候选的零秩退化仅是数值对照。

## 零信号发现与检出能力

| signal_scale | n | empirical | legacy |
|---|---|---|---|
| 0.0000 | 64 | 0.0000 | 1.0000 |
| 0.0000 | 128 | 0.0000 | 1.0000 |
| 0.0000 | 256 | 0.0000 | 1.0000 |
| 0.0000 | 768 | 0.0000 | 0.7100 |
| 0.5500 | 64 | 0.0400 | 1.0000 |
| 0.5500 | 128 | 0.0900 | 1.0000 |
| 0.5500 | 256 | 0.1000 | 1.0000 |
| 0.5500 | 768 | 0.3900 | 1.0000 |
| 1.0000 | 64 | 1.0000 | 1.0000 |
| 1.0000 | 128 | 1.0000 | 1.0000 |
| 1.0000 | 256 | 1.0000 | 1.0000 |
| 1.0000 | 768 | 1.0000 | 1.0000 |

signal_scale 为条件均值相对固定候选的倍率。每格 100 次独立重复。旧规则在无信号时 400 次实验中有 371 次发现非零秩，独立门控仅放行 3 次。经验阈值在该组消除误选；完全匹配强信号两规则均检出，接近盈亏边界的信号检出明显下降。null_signal_monte_carlo.csv 同时列出每次的精确总体收益、独立 selection、raw/gated test 和迹恒等误差。

## 多头、同候选空间和普通集成

以下为原始修正的相对改善百分比。对照间共用完全相同的候选哈希；单头独占总时间秩预算。不同候选家族间允许独立训练，不能把它们的差异归功于几何。

| backbone | router | contextual_ridge | dynamic_orth | global_orth | ridge | single_cross |
|---|---|---|---|---|---|---|
| DLinear | J1 | -10.6859 | 0.3238 | 0.5919 | -6.3271 | 0.9371 |
| DLinear | J2 | -6.3271 | 0.5919 | 0.5919 | -6.3271 | 1.0043 |
| DLinear | combined | -7.2508 | 0.4211 | 0.2851 | -6.7567 | 0.7792 |
| DLinear | geom_no_ood_filter | -6.3388 | 0.6298 | 0.5919 | -6.3271 | 1.0350 |
| DLinear | history96 | -12.0100 | 0.6832 | 0.5919 | -6.3271 | 1.0833 |
| DLinear | identity_cross | -6.7567 | 0.2851 | 0.2851 | -6.7567 | 0.7363 |
| DLinear | legacy | -6.3271 | 0.5919 | 0.5919 | -6.3271 | 1.0043 |
| DLinear | matched_no_identity | -8.7238 | -0.9546 | -0.9546 | -8.7238 | 0.7394 |
| OLinear | J1 | -6.4243 | -3.1116 | -3.1783 | -3.5735 | -2.1979 |
| OLinear | J2 | -9.4630 | -1.2141 | -3.1783 | -3.5735 | -1.0362 |
| OLinear | combined | -6.7684 | -0.9178 | -1.3724 | -2.6328 | 0.1513 |
| OLinear | geom_no_ood_filter | -9.7825 | -2.4012 | -3.1783 | -3.5735 | -1.2669 |
| OLinear | history96 | -10.5730 | -2.1361 | -3.1783 | -3.5735 | -1.2677 |
| OLinear | identity_cross | -6.7684 | -0.9178 | -1.3724 | -2.6328 | 0.1513 |
| OLinear | legacy | -10.5730 | -2.1361 | -3.1783 | -3.5735 | -1.2677 |
| OLinear | matched_no_identity | -12.2540 | -0.6266 | -1.3860 | -5.0323 | -0.8953 |
| PatchTST | J1 | -7.8637 | -3.1583 | -3.0453 | -3.7951 | -0.5907 |
| PatchTST | J2 | -3.7951 | -3.0453 | -3.0453 | -3.7951 | -0.5868 |
| PatchTST | combined | -7.3265 | -0.9782 | -2.9284 | -5.9661 | -0.1483 |
| PatchTST | geom_no_ood_filter | -4.8449 | -2.7203 | -3.0453 | -3.7951 | -0.5420 |
| PatchTST | history96 | -6.0960 | -1.4367 | -3.0453 | -3.7951 | -0.1225 |
| PatchTST | identity_cross | -5.9661 | -2.9284 | -2.9284 | -5.9661 | -0.2318 |
| PatchTST | legacy | -3.7951 | -3.0453 | -3.0453 | -3.7951 | -0.5868 |
| PatchTST | matched_no_identity | -8.4904 | -5.4326 | -5.4326 | -8.4904 | -0.4509 |

在上表 24 个预设模型/配置均值中，多头优于单 cross 的有 1 个，动态优于全局的有 14 个（排除 1e-5 个百分点内的数值平局）。这些配置共享数据、候选或同一预测，计数用于描述，不能当作独立胜率检验。原始动态 MSE 优于普通 ridge 的组合有 24/24 个，优于状态相关 ridge 的有 24/24 个。投影对普通混合有约束作用，但更有竞争力的对手是单 cross。结果不足以支持稳定的多头或动态优势。可通过候选 Gram 谱、有效秩、分支收益、负收益块比例进一步检查重叠和分工。

identity_cross 在 OLinear 上较匿名 legacy 缓和退化，但参数匹配的匿名模型在该任务的平均 MSE 更低。DLinear 的身份版本未超过 legacy；PatchTST 的身份版本仍退化。身份信息改变了可表达函数，现有开发结果无法把整体收益单独归于身份。combined 在 DLinear、PatchTST 的跨种子平均多头收益均低于同候选单 cross，OLinear 的 combined 与 identity_cross 使用相同的原生 96 步历史。

直接残差采用同信息预算的 P_fit+G_geom，宽度由参数量选定。其总体门控后的相对改善如下。

| backbone | candidate_family | delta_pct |
|---|---|---|
| DLinear | identity_cross | -1.6835 |
| DLinear | legacy | -2.6386 |
| DLinear | matched_no_identity | -4.2115 |
| OLinear | identity_cross | -8.2450 |
| OLinear | legacy | -6.0638 |
| OLinear | matched_no_identity | -8.4283 |
| PatchTST | identity_cross | -7.4045 |
| PatchTST | legacy | -8.5039 |
| PatchTST | matched_no_identity | -6.8142 |

## 解释、成本与研究判断

float64 求解 frame 最大正交误差 3.84e-15，部署时的 float32 存储 frame 为 3.2e-08。分批检查所有开发窗口，在实际 float32 最终预测上，部署收益加和误差最大 1.08e-08、删除误差最大 1.95e-09。组内旋转后首个固定 batch 的原始分量差最大 2.98e-07。另在 float64 指标核算路径上，收益加和与删除误差分别为 4.76e-10 和 4.76e-10。跨种子匹配后分支 projector 距离范围 0–2.11，同 origin 分支输出 RMSE 范围 0–0.154，收益符号一致率范围 0.0%–100.0%。秩不等时主角只覆盖较小秩，必须联合读秩差和 projector 距离。时间块的重新拟合稳定性见 block_gain_diagnostics.json。

共核验 72 个 native wrapper，最大 native/cache 基线误差 0，最大最终预测差 0。相同 batch 的仅预测路径耗时为基模的 1.65–24.95 倍，完整 aux 单列。各组的可训练参数、绝对增加时间、存储和 GPU 峰值见 costs.csv；GPU 热身 4 次、同步计时 30 次，单机测量不能直接外推。

保留有效配置、原子校准、身份契约、零秩、单头和父空间路径。身份修复了不当交换对称性，真实收益依任务变化。history96 与去除发现阶段 OOD 过滤值得继续作对照，尚无足够块数确认部署收益。下一步优先用新的独立时间段冻结候选及父空间，按已锁定策略比较局部增量；同步以单 cross 作为父模型。保留当前负结果。

可复核材料包括 decision_table.csv、theory_notes.md、原始测试日志、单元格 JSON/CSV，以及 figures 中按既定规则选出的案例。
