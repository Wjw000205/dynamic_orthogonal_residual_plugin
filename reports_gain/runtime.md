# 动态正交分解的部署与历史回放

[推理入口](../gain_runtime.py)加载月度策略、该月共享的岭权重和对应 seed 的两个神经头。示例以仓库根目录为起点。其他工作目录可传绝对路径并让 Python 能导入模块。

~~~python
from gain_runtime import load_predictor

model = load_predictor("reports_gain/2022-01/2027", arm="dynamic", device="cpu")
prediction = model.predict(X, B, channel_ids, target_ids)
aux = model.predict(X, B, channel_ids, target_ids, return_aux=True)
~~~

- X 为 [N,336,21]，B 为 [N,96,21]。调用方提供与该月绑定的同一 DLinear 预测和原训练标准化尺度下的历史输入。按数据实际顺序传入两个 ID 列表。推理入口根据保存的通道集合重排输入，并按 B 的目标顺序返回输出。通道名称可核对 model.channels，完整尺度和字段映射见[数据回执](data/source_receipt.json)。
- 每个月和目标都有自己的分组。选择对应起报月、仅用此前资料确定的制品。部署只需 X、B 和已保存的决策。加载时校验版本、候选顺序、权重 SHA、正交性和完整列归属。运行时不会从传入的 B 自动识别基模或单位。
- component_predictions 为 [N,K_max,96,21]，包含实际执行的时间域修正。关闭组与填充组为零。沿第 1 维求和后加 B 得 prediction。final_coefficients 为 [N,96,21]，其前八个坐标属于计划选出的旋转基，其余坐标属于原 DCT 基。不同目标或月份的系数可能使用不同坐标。
- K 是每个目标的非空组数，含已关闭组。ranks 和 enabled 分别给出每组秩与开关，active_K 和 active_rank 只计实际启用组。plans 记录每个目标的低频旋转矩阵、分组列号、候选编号及各历史时段证据。候选顺序见 expert_names。当前实现先算全体候选，再按组执行选择。

## 核验

从仓库根目录运行 `python -m pytest -q test_gain_policy.py test_gain_heads.py` 与 `python check_gain.py`。前者包含合成算子、风险惩罚、可变秩、独立门控、关闭、重建、权重往返及结构拒绝测试。后者先验证训练锁和策略锁，再按归档 fit 与 legacy 时钟索引逐月调用原始 [DCT 四组训练算法](../fit_weather_moment_ridge.py) 独立复算，用所有 seed 检查每个目标四组选择与实际预测。所有输入均在评价月之前。

动态策略每月从 legacy 起点均匀抽 12 个历史窗口。CPU 上分别用实际加载器及显式逐组投影计算修正，并核对输入与目标独立重排、组秩、边界、全关回退和预测重建。门控计数按月 × seed × 目标统计，一套开关对该月所有窗口相同。详细环境、哈希、误差与逐项记录见[回放回执](runtime_check.json)。

实测 12 个月、3 个 seed 的 36 份正式制品。756 个目标决策中，129 个全关、626 个部分开启、1 个全开。全关精确返回 B，重排后的预测、分量与系数逐值一致。分量和重建最大绝对差 2.67×10⁻¹⁵，显式投影差 2.71×10⁻¹⁴。旧四组岭的动作选择全部一致，预测最大绝对差 4.00×10⁻¹⁵。
