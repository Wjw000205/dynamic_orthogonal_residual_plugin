# 复现和审计记录

## 起点与变更范围

工作分支 main，开始时 HEAD 为 `5c73e93cf3daab7dd29260aae0279d6edabcf53b`。工作区已有未提交的 Weather 实验、脚本、结果和说明。直接继承本地 gain-soft-v2 归档，单独取出这个 commit 无法重建本轮。保留前版文件和旧入口，新版本为 gain-cal-v3，输出均在本目录。推理以新入口显式选方案，默认 cal，与提前登记的主比较一致。

复现需完整工作区中的 vendor/DLinear、reports_adaptive/data 与其 timeline、reports_oci_v2/banks/weather_DLinear_96.pt、reports_soft 及上游代码和制品。实际训练使用 Windows、my_fram 环境、PyTorch 2.5.1+cu121、cuda:0。涉及 NumPy、pandas、SciPy、threadpoolctl、PyTorch 及仓库已有的上界求解依赖。源站和许可见[数据说明](data/README.md)。[基模与数组身份](timeline.json)记录冻结的原生 DLinear 权重 SHA-256 为 `48d2c2b7fb021531f0472823fd451f6c30ec2554e1d65d0a70e408d2e1dd0956`。

## 时序和训练

- [协议](protocol.json)预先指定月份、seed、主对照、损失和消融。2023 年已看过的样本外结果全部转为开发监督。新校准获得这部分额外标签。动态组的常数、分频与删特征对照使用相同的额外监督。2024 年评价标签不参与全局校准器拟合和调参。
- 每月用之前第 35 天至第 14 天之间完整标签窗口均匀抽 384 个起点，重新训练同一池专家。四个岭系数为 100、10、1、0.1，每个岭回归器保存 872,928 个系数。MLP 17,024 参数，TCN 14,722 参数。两者用 AdamW，学习率 0.001，权重衰减 0.0001，梯度范数上限 1，批量 16，各 6 轮、144 步。按固定第 6 轮保存，无评价月早停。训练曲线记录 fit MSE，不能由此判断选择集已经收敛。
- 月前最后 14 天划为四个 84 小时段，要求未来 96 步在本段内。沿用 v2 的前三段分组、匹配和四段定强度，匹配与强度均可借用前三个月各自的月前校准统计。历史预热从 2023 年 10–12 月归档读取。过去时段的专家来自各自月份，跨期稳定性同时受到训练变化和环境变化的影响。
- 各月拟合、校准、评价标签互不跨越当月相应边界。较早评价月的观测在后续月份已到达，可按滚动规则成为后来的历史、拟合或校准数据。每月锁定一套策略，在月内所有合法连续起点上逐步读取已到达的历史。只保留完整无缺测的窗口。[起点和缺段](data/window_support.csv)
- 共 36 次专家池实训，所有对照复用对应权重。确定性岭结果逐 seed 检查相同，按月共享一份文件。训练回执累计约 48.23 秒，所有策略合计选择约 92.91 秒。[逐次计时](cost.csv)按代码内计时段汇总，不包括数据准备、历史校准拟合、评分、上界求解和进程启动。没有测量线上延迟。新增乘数已写入月度决策，推理无需在线重算 jackknife。
- 所有月度计划在统一打开 2024 评分前锁定。冻结协议、回执和证书可检查内容绑定和时序，未使用外部时间戳服务。逐月剔除、风险分档、各月最优公共乘数均为评分后诊断，未反馈给模型。

## 只读核验

从仓库根目录运行。第一条核对锁文件、源代码、制品、时间顺序和关键结果链。第二条复查数值证书。

~~~bat
python verify_cal.py
python cal_ceiling.py --check
python -m pytest -q test_cal_policy.py test_cal_runtime.py test_soft_policy.py test_soft_ceiling.py
~~~

已运行仓库内排除 vendor 的 29 个 test*.py 文件，[118 项测试及 25 项子测试通过](tests.txt)。新增测试覆盖单纯形边界条件、缺段、单段、逐段删除、近期反转、层级收缩、通道映射和实际执行系数。[独立回放](runtime.md)检查全部 36 份计划对应的历史输入。评分另核验每份首批部署输出和整批正交收益恒等式，全期最大绝对误差 2.05×10⁻¹⁴ 以下。上界另有 36 份[数值证书](ceiling_check.json)。

## 从头重训或回放

在工作副本中运行，保留现有结果作为参考。要强制重新训练，在新副本里仅为 reports_cal 提供 protocol.json 和 data/source/mpi_roof_2024.zip，保留上游依赖原样。训练和策略入口会在已有回执有效时复用。评分与制表会写结果，耗时等字段可能使新回执哈希不同。跨平台换行、压缩库和 GPU 环境也会影响字节级哈希。

~~~bat
python prepare_cal_weather.py
python cal_data.py
python train_cal.py
python fit_calibration.py
python select_cal.py
python check_cal_runtime.py
python score_cal.py
python cal_ceiling.py --workers 3
python cal_ceiling.py --check
python summarize_cal.py
python capture_cal.py
python report_cal.py
python verify_cal.py
~~~

[校准拟合代码](../fit_calibration.py)读取旧归档的真实样本外组收益。[分频校准](../cal_policy.py)使用历史风险的充分统计量，设旧实际修正为 p、观测残差为 e、保留比例为 w。逐组优化 w² E‖p‖² − 2w E〈p,e〉 加正则，省略的项与 w 无关。训练权重和特征见[历史决定](development.csv.gz)和[拟合参数](attenuation.json)。[选择入口](../select_cal.py)只用月前可得标签生成方案。[推理入口](../cal_runtime.py)按存储的几何、专家和强度执行。[评分](../score_cal.py)、[配对及损失诊断](../summarize_cal.py)、[兑现率](../capture_cal.py)和[制表](../report_cal.py)均不更改模型。

## 制品索引

- [训练锁](training_lock.json) · [校准锁](calibrator_lock.json) · [策略锁](policy_lock.json) · [评分锁](evaluation.json) · [汇总锁](summary_lock.json) · [兑现率锁](capture_lock.json) · [表格锁](tables_lock.json)
- 每月保存 windows.json、ridge.pt，每个 seed 保存 heads.pt、fit.json、calibration.npz、plans.json.gz、selection.json。[示例曲线与权重身份](2024-01/2027/fit.json) · [示例选择回执](2024-01/2027/selection.json)
- 各月 origins.csv.gz 保存起点级配对损失，groups.csv.gz 保存逐组实际和事后收益，evaluation_*.npz 保存评分矩阵，ceiling_*.npz 保存证书。[逐月逐 seed](by_fold_seed.csv) · [配对差值](effects.csv) · [逐组损失汇总](regret.csv) · [上界说明](ceiling.md)
- 真实任务没有可观测的条件均值。本轮只报告观测风险及给定专家池的事后收益范围。限岭组的 match_gain 也允许回看完整专家池，用于与动态组统一比较。
