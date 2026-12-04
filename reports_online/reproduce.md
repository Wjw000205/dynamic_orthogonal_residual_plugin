# 在线校准复现记录

## 起点和依赖

开始时位于 main，HEAD 为 `5c73e93cf3daab7dd29260aae0279d6edabcf53b`。工作区已有未提交的多轮 Weather 实验。此次使用实际存在的 gain-cal-v3 代码、校准系数、历史矩阵和权重身份，单独取出该 commit 不具备这些依赖。新增 gain-online-v4 入口和 reports_online 目录，原模型和报告继续保留。

运行环境为 Windows、my_fram、PyTorch 2.5.1+cu121，训练和批量评分使用 cuda:0。需保留仓库现有 Python 依赖、vendor/DLinear、reports_adaptive/data、reports_oci_v2/banks/weather_DLinear_96.pt、reports_soft 与 reports_cal 归档及依赖源码。冻结基模 SHA-256 为 `48d2c2b7fb021531f0472823fd451f6c30ec2554e1d65d0a70e408d2e1dd0956`。完整身份以[时间线回执](timeline.json)为准。

## 直接核验现有结果

在仓库根目录运行。第一条只读核验数据、源文件、权重、策略、预测、表格、月份顺序和冷启动。第二条重新核验全部数值证书。

~~~bat
python verify_online.py
python online_ceiling.py --check
python -m pytest -q test_online_policy.py test_online_runtime.py
~~~

实际执行了仓库中排除 vendor 的 31 个 test*.py 文件。[126 项测试和 25 项子测试通过](tests.txt)。包括未到期标签任意扰动、到期边界、非均匀时间、组内换基、分类型更新、重排、迟到和状态恢复。

[真实逐笔核查](runtime.md)覆盖 1 月、6 月三个 seed，共 914 个不同起点、7,800 次预测。包含缺口和保存恢复。相对批量评分快照，强度最大绝对差 7.39×10⁻⁷ 以下，单次 MSE 差 8.20×10⁻⁹ 以下。全年批量评分核验每个起点的正交收益可加性，最大误差 1.58×10⁻¹⁴ 以下。

## 从头训练和滚动评分

建议使用单独副本保留现有证据。重新训练时，副本中的 reports_online 仅需协议、原始 2025 ZIP 和说明文档。上游归档保留不变。已有回执时，训练和月初选择会核验并复用。评分和汇总会写入文件，训练耗时、设备、库和换行差异可能改变哈希。

~~~bat
python prepare_online_weather.py
python online_data.py
python train_online.py
python select_online.py
python score_online.py
python check_online_runtime.py
python summarize_online.py
python online_ceiling.py --workers 3
python online_ceiling.py --check
python capture_online.py
python report_online.py
python verify_online.py
~~~

### 实际训练和信息边界

- [数据制备](../prepare_online_weather.py)校验原始年度档、21 个变量和前缀历史，沿用原训练尺度。新评价从 2025 年 1 月 1 日 00:10 开始，每月预测窗口标签完整落在该月。历史可跨月。时间线、异常和支持数量见[数据记录](data/README.md)。
- [月度训练](../train_online.py)在各月开始前第 35 天至第 14 天之间取 384 个完整起点。四个岭惩罚为 100、10、1、0.1，确定性权重逐 seed 复核相同并按月共享。MLP 17,024 参数，TCN 14,722 参数。各自 AdamW、学习率 0.001、权重衰减 0.0001、梯度范数上限 1、批量 16、固定 6 轮 144 步。每个 seed 每月重训。各臂复用同一池。训练回执计时合计 48.33 秒，月初选择 74.90 秒，不含前置历史拟合、预处理、进程启动、在线评分和证书求解。未测线上吞吐量。
- [月初选择](../select_online.py)使用月前最后 14 天的四个 84 小时区间及前三个月各自的月前统计。1 月历史从 2024 年 10–12 月读取。v3 的低高频独立参数与限岭常数均沿用 2023 年拟合值。v2 的初始几何、分组和选型保持原规则。各月的模型和初始决策在统一评分前锁定。先前月份的观测在后续月份已到达，可进入规定历史窗口。
- [逐起点评分](../score_online.py)先计算仅依赖历史和基模输出的原始预测，另存真实投影，再按到期截止位置截取加权前缀和。预测起点 t 最多能读取 s≤t−96 的投影。提前算出的后续标签只进入其到期后的前缀或事后评分。没有用全年标签选择更新速度、专家、阈值或 seed。实时接口按事件顺序逐笔执行相同规则。
- 第一次批量评分把六套月初旋转直接用于十二套非基模预测，维度不符，在首批重建时报错。修复为按来源展开旋转后，从第一月完整重跑。训练和策略未变。第一次制表还发现不同分母的比例列名重复，已修正列名并重算、核验全部汇总。没有以确认成绩再选择参数。

### 制品索引

[协议](protocol.json) · [训练锁](training_lock.json) · [月初决策锁](policy_lock.json) · [评分锁](evaluation.json) · [运行时回放](runtime_check.json) · [统计锁](summary_lock.json) · [上界核验](ceiling_check.json) · [兑现率锁](capture_lock.json) · [表格锁](tables_lock.json)

各月份包含 windows.json、ridge.pt、origins.csv.gz、groups.csv.gz、评价矩阵和证书。每个 seed 有 heads.pt、fit.json、calibration.npz、plans.json.gz、selection.json 和 trace.npz。示例见[训练曲线](2025-01/2027/fit.json)、[选择回执](2025-01/2027/selection.json)和[在线强度快照](2025-01/2027/trace.npz)。

组表只列低频决策，high_gain 为对应通道全部高频收益，仅在第一行计入一次。gain、old_gain 和 oracle 分别为低频实际收益、保持月初强度的收益和逐起点最优低频强度的收益。按组求和后除以通道数，再按起点数汇总。up_gain、down_gain 比较实际强度和月初强度。too_large、too_small 比较实际和事后最优强度，两套拆分含义不同。

[统计口径](statistics.md) · [上界证明](ceiling.md) · [联合上界和事后诊断代码](../capture_online.py) · [逐月逐 seed 数据](capture_by_fold_seed.csv)
