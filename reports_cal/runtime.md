# 月度校准模型的推理与核验

[加载代码](../cal_runtime.py)提供 `gain-cal-v3` 独立入口。模型部署需要月份目录下的 `ridge.pt`、对应 seed 子目录中的 `heads.pt` 和 `plans.json.gz`，保持上述相对层次。还需可导入的 `cal_runtime.py`、`soft_runtime.py`、`gain_runtime.py`、`gain_heads.py` 和 `orthogonal_bands.py`。前向不读取研究报告、校准标签或评价文件。

~~~python
from cal_runtime import load_predictor

model = load_predictor("reports_cal/2024-01/2027", arm="cal", device="cpu")
forecast = model.predict(X, B, channel_ids, target_ids)
aux = model.predict(X, B, channel_ids, target_ids, return_aux=True)
~~~

- X 形状为 [N,336,21]，B 形状为 [N,96,21]。输入使用冻结 Weather DLinear 的原训练尺度。调用者需保证起报月、基模与单位对应，加载器不从 B 反推这些信息。传入的 ID 必须按实际列顺序提供，支持输入和目标独立重排，未知、缺失、重复 ID 会被拒绝。预测顺序与 B 一致，输出为 FP64。GPU 可指定 `device="cuda"`。
- 默认方案 `cal` 保留原动态分组和专家。另可指定 `cal_fixed`、`cal_ridge`，或其对应的未追加校准对照 `soft`、`soft_fixed`、`soft_ridge`。使用各月已经确定的策略。更换时间范围后需重做历史拟合与校准。
- `raw_coefficients` 为已选专家在当前坐标中的未缩放系数。`final_coefficients` 已应用最终强度一次。两者均为 [N,96,21]。每个目标前八个坐标对应该目标的低频旋转，余下方向使用 DCT 基。`component_predictions` 为 [N,K_max,96,21] 的实际修正，各组沿第 1 维求和再加 B 得到 `prediction`。关闭和填充部分均为零。
- `owner`、`ranks`、`K`、`enabled`、`active_K` 和 `active_rank` 分别描述列归属、组秩、非空组数、执行标记、启用组数和启用秩。`plans` 依据目标顺序列出具体分组和专家编号，对照 `expert_names` 可查候选名。
- `alpha_before` 为原强度，`attenuation` 为保留比例，二者乘积等于实际执行的 `alpha`。另返回区间 [0,1] 中的 `uncertainty`、`instability` 与 `reversal` 诊断分数。这些字段形状均为 [21,K_max]。读取五个新增字段时应同时检查 `has_calibration`。旧对照和填充位置该掩码为假，新增字段仅用零占位。分数与强度按月、目标和组确定，不能解释为逐样本误差概率。

## 核验

在仓库根目录执行 `python -m pytest -q test_cal_runtime.py`。合成测试覆盖全关回退、部分收缩、重建、正交、通道独立重排、异目录加载和错误元数据拒绝。

锁定后运行 `python check_cal_runtime.py`。脚本核验训练、校准与决策锁，每折均匀抽取至多 12 个历史拟合输入，仅使用 X 和 B。对三个校准版本分别核查与对应旧方案的组归属、旋转、专家、原强度是否相同，并独立构造时间域投影，逐组核对实际分量、重排、正交和重建。[回放脚本](../check_cal_runtime.py) · [核验记录](runtime_check.json)

## 已运行结果

5 项单测通过。归档回放覆盖 2024 年 12 个月、每月 3 个训练 seed，每月相同的 12 个历史输入在三个 seed 上复用。基模在 CUDA 上生成 B，插件在 CPU 回放。三个校准版本均保留对应对照的组、基、专家和原强度。

| 核查量 | 最大绝对误差 |
|---|---:|
| 目标重排还原、关闭分量、强度乘积、旧方案回放 | 0 |
| 独立投影后的实际系数 | 5.06 × 10⁻¹⁴ 以下 |
| 实际分量 | 4.26 × 10⁻¹⁴ 以下 |
| 分量两两内积 | 4.16 × 10⁻¹⁴ 以下 |
| 最终重建 | 2.23 × 10⁻¹⁵ 以下 |

在 `cal` 的 11,099 条月份、seed、目标、组决策中，10,717 条强度低于原方案。校准后 232 条强度为零，10,589 条介于零和一之间，278 条为一。回放说明收缩已落实到预测中，泛化收益仍需查阅滚动评价。
