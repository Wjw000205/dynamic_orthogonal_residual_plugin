# 2025 年 Weather 滚动比较的统计口径

在仓库根目录运行 `python summarize_online.py`。脚本先核验评价清单中每个文件的 SHA-256，再逐月核对起点、seed、模型和损失。每个起点必须有协议规定的全部组合，且各 seed 共享同一基模误差。输出文件的哈希、评价清单身份和汇总代码身份记录在 [summary_lock.json](summary_lock.json)。[协议](protocol.json) · [汇总代码](../summarize_online.py)

## 误差与配对

`scope=all` 使用全部 21 个目标通道。`scope=no_rain` 仅在计分时去掉降雨量 `rain (mm)`，保留同一批预测和起点。两种口径均在基模训练尺度上，对每个起点的 96 步和保留通道求平均。MSE 为主要指标，MAE 为辅助指标。年度汇总按有效起点数加权。同一个起点先在三个训练 seed 上平均，每月起点数的差异会影响全年贡献。

增益统一取参照误差减候选误差，正值表示候选更好。配对比较固定起点和 seed。`reference_minus_arm` 是两组损失之差，`base_mse_gain` 是相对冻结 DLinear 的 MSE 增益。所有判断使用未舍入值。

| 制品 | 内容 |
|---|---|
| [summary.csv](summary.csv) | 全年汇总，`n_origins` 只计不同起点 |
| [by_seed.csv](by_seed.csv) | 每个训练 seed 的全年结果 |
| [by_fold.csv](by_fold.csv) | 每个月跨 seed 均值 |
| [by_fold_seed.csv](by_fold_seed.csv) | 每个月、每个 seed 的结果 |
| [effects.csv](effects.csv) | 每个 seed 的逐月和全年配对差 |
| [paired.csv](paired.csv) | 逐月和全年配对差、连续块区间及覆盖率 |
| [runs.csv](runs.csv) | 连续起点段的首尾时刻和区间资格 |
| [leave_one_out.csv](leave_one_out.csv) | 每次剔除一个月后，其余起点的配对差 |
| [stability.csv](stability.csv) | 各对照的稳定性判定、退步月份、整月区间和逐月剔除范围 |

## 稳定性

按协议分别检验 online 对 cal、cal_ridge、ridge_constant 和基模，以及 online_ridge 对 cal_ridge 的全通道 MSE。其余比较、MAE 和去降雨量结果用于补充分析。每对模型独立判定，`stable` 同时要求三个 seed 的全年差值都大于零、跨 seed 月均差值在至少七个月大于零、逐一剔除任意一个月后的全年差值均大于零。剔除只改变汇总权重，沿用原时间线上已经产生的预测。平局单列。`paired.csv` 中沿用的 `persistent` 要求对应范围内每个月的每个 seed 都为正，条件更严格。

## 两种重采样

- 连续块区间沿用上一轮算法。先对同一起点的 seed 取均值，按月切分，再按十分钟时钟断点切分。仅在长度至少 192 个起点的段内有放回抽取长度 96 的连续块，尾部余数另抽对应长度，保留各段样本量。随机种子 318911，重复 2,000 次。每段抽样和先减去该段抽样均值，再合并并加回覆盖样本的观测均值，取 2.5% 与 97.5% 分位数。短段仍进入全量点估计。覆盖不完整时 `lower/upper` 留空，`covered_lower/covered_upper` 仅对应 `covered_mean`。
- 整月敏感性包括全部起点。每次等概率有放回抽 12 个月，所有模型共享同一次月份抽取。用入选月份的配对差总和除以其起点总数，重复月份按抽中次数计入。随机种子 481065，重复 10,000 次，`month_lower/month_upper` 为直接百分位区间。

区间以这批已训练的参数、几何和已实现的滚动预测路径为条件。逐 seed 表反映当前训练随机性的差异。重采样沿用已产生的在线状态轨迹，几何估计和重新训练带来的波动仍待评估。仅有一年、12 个月，季节差异和跨月历史共享会影响整月可交换性。整月结果用于探索对月份构成的敏感性。所有区间均为逐项区间，未做多重比较校正。
