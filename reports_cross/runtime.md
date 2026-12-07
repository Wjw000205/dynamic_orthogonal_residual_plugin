# 跨任务插件的在线推理和回放

[加载入口](../cross_runtime.py)默认使用 `online_ridge`，也可选择 `online`、`online_constant` 等。每个实例绑定任务、时段、训练 seed 和方案。保留时段目录中的共享 `ridge.pt` 和对应 seed 子目录的 `heads.pt`、`plans.json.gz`。接口校验两份权重摘要、专家顺序、输入维度、在线规则和几何。调用者提供对应冻结基模的预测和原生训练尺度。基模、列名和尺度见 [ETTh1 输入](ett.md)和 [Weather 输入](weather.md)。

~~~python
from cross_runtime import load_predictor

p = load_predictor("reports_cross/ETTh1_OLinear_96/block01/2027", device="cpu")
ids = list(p.channels)
t = p.start
first = p.predict(t, X_t, B_t, ids, ids)
# 在完整标签到达的时刻先结算，再发出该时刻的预测。
p.settle(t, Y_t, ids, available_at=t + 96)
out = p.predict(t + 96, X_next, B_next, ids, ids, return_aux=True)
p.save_state("stream.pt")
~~~

- 示例假定标签准时到达。实际逐时运行时，在每个 tick 先按到达顺序结算所有已到期且新到达的窗口，再发出当前预测。延迟标签使用实际到达时刻。确认无法完整结算的已到期窗口可调用 `skip(origin, available_at)`。重复、过早或回溯结算会报错。
- 时间以第一步预测标签对应的整数采样索引表示。ETTh1 以 Unix 日期起算的小时数计，Weather 以十分钟数计。两者均按数据原始时钟编码。96 步到期分别对应 96 小时和 16 小时。半衰期 288 步分别为 12 天和 48 小时。只在保存的左闭右开时段内推理，换段重新加载。恢复时用对应检查点新建同一方案，再调用 `load_state("stream.pt")`。
- 本轮 X 为 [336,C]，B 和 Y 为 [96,C]，均可带长度为 1 的批次维。ETTh1 有 7 个通道，Weather 有 21 个。输入与目标可分别重排，必须传实际 ID。输出 `prediction` 按 B 的列顺序排列，形状为 [1,96,C]。结算的 Y 也须提供对应 ID。
- `raw_coefficients` 与 `final_coefficients` 给出缩放前和实际执行的系数。`prior`、`alpha` 和 `owner` 是逐列强度与归属，同组多列共享强度。`component_predictions` 为 [1,K_max,96,C]，沿组维求和再加基模即最终预测。`mass` 是按预测长度折算的折扣权重，`cross` 与 `power` 是低频组累计内积和能量。

## 回放方法

在仓库根目录运行 `python check_cross_runtime.py`。程序对每项新任务的首个评价段，依时间顺序处理前 193 个合格起点，覆盖三个 seed 和两种在线方案。它读取同一缓存中的原生基模预测，在 CPU 单笔运行插件，反转输入列、循环移动目标列，并在第 97 次预测前保存和恢复状态。每个起点直接检查已到期权重、重建恒等式、高频强度和 MSE、MAE，还按稀疏快照比对低频强度。标签仅在完整到期后参与状态更新。

沿用先前单笔 CPU 与批量 GPU 回放容差。MSE、MAE 允许绝对差 10⁻⁷ 加相对差 2×10⁻⁵，强度允许绝对差 2×10⁻⁵，权重和重建的绝对差分别为 10⁻¹² 和 10⁻¹⁰。逐项核验见[脚本](../check_cross_runtime.py)和[回执](runtime_check.json)。

## 实际回放结果

ETTh1 的 DLinear、OLinear、PatchTST 和 Weather 的 OLinear 全部通过。24 条预测流共发出 4,632 次预测、结算 2,328 次历史窗口，并核验 144 条强度快照。三个 ETTh1 基模共享同一批 193 个时间起点，Weather 另有 193 个起点。表中报告单笔相对批量评分的最大绝对差，重建行比较单笔预测与基模加组件之和。

|检查项|最大绝对差|
|---|---:|
|低频执行强度|5.213 × 10⁻⁷|
|累计权重与直接求和|1.333 × 10⁻¹⁵|
|组件重建|2.665 × 10⁻¹⁵|
|MSE|4.146 × 10⁻⁸|
|MAE|1.319 × 10⁻⁸|

回放覆盖每项任务首段的冷启动、首次成熟和随后的 96 次更新。其余时段的结果来自批量评分。
