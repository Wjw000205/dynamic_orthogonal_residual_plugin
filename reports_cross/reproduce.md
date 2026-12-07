# 跨基模、跨数据集实验复现

## 起点与运行条件

工作区起点为 main 的 `2013f0bdea15d26dfd62e51c38d180766e06c6d8`，同时依赖本地前两轮 Weather 归档。新接口版本为 `cross-online-v1`。[本轮协议](protocol.json)固定了任务、训练种子、时间边界、主要比较和稳定性标准。

在仓库根目录运行以下命令。本轮使用 Windows、my_fram 环境、PyTorch 2.5.1+cu121 和 CUDA。保留 vendor 中的原生仓库、各任务 reports 下的配置、权重、缓存及 OLinear 矩阵，保留 ETTh1 原生清单指向的 CSV，以及 reports_adaptive、reports_soft、reports_cal、reports_online 和前序依赖。原始缓存、外部 CSV 和大文件需在本地可用。输入及权重身份见 [ETTh1](ett.md)和 [Weather](weather.md)。Weather PatchTST 缺少可核验的训练完成和缓存绑定，未计入本轮。

## 五项任务如何划分

|数据和基模|原生历史步数|插件历史步数|评价段|各任务起点数|
|---|---:|---:|---:|---:|
|Weather DLinear，复用前轮主评分|336|336|12 个月|46,961|
|Weather OLinear|96|336|12 个月|46,961|
|ETTh1 DLinear|336|336|4 段|2,640|
|ETTh1 OLinear|96|336|4 段|2,640|
|ETTh1 PatchTST|336|336|4 段|2,640|

所有任务预测 96 步，保留各自原生训练尺度、配置和冻结权重。OLinear 与其余基模的对照同时包含原生历史长度的改变。插件已按每个任务、时段和 seed 单独拟合。Weather 2023 年开发监督得到的衰减参数、常数和在线规则固定后移用，时间分组、专家、匹配和段初强度均用各任务自己的历史计算。种子为 2027、2028、2029。不同基模和 seed 共享同一数据集内的起点。

### ETTh1

原生训练与选择截止于第 11,520 行之前，官方测试覆盖 [11,520,14,400)。插件可使用原生选择结束之后已经到达的观测，包括已过去的官方测试标签。插件评价使用原文件第 [14,400,17,420) 行，对应 2018 年 2 月 21 日 00:00 至 6 月 26 日 19:00。按顺序分成四段，每段 755 小时，只保留未来 96 步完整落在段内的 660 个起点。

每段前 768 小时划为四个 192 小时校准期，每期有 97 个合格起点。再往前的 480 小时用于拟合，385 个合法窗口中均匀抽 384 个。预热段的起点位于首个评价段之前 1,440 和 720 小时，首段可借用这两段的校准矩阵。自第二个评价段起，可用最近三段。追加历史标签后的扩展评价不能与原生官方测试表直接比较。

### Weather

沿用前轮 2025 年 1–12 月评价起点和 2024 年 10–12 月预热起点。每月在月初前第 35 天到第 14 天之间抽 384 个拟合起点。最后 14 天分成四个 84 小时校准期，完整观测到达后才可用。缺失窗口和跨月标签按前轮规则排除。2025 年此前已用于诊断，换基模结果属于开发证据。

### 训练、反馈与统计

四个新增任务合计 99 次专家池拟合，含 ETTh1 的 54 次和 Weather 的 45 次，其中 27 次仅用于预热。岭惩罚为 100、10、1、0.1。MLP 和 TCN 分别训练 6 轮，每批 16，固定第 6 轮，使用 AdamW、学习率 0.001、权重衰减 0.0001 和梯度范数上限 1。对应学习曲线、参数量、耗时与权重摘要保存在各时段各 seed 的 fit.json。确定性岭参数按时段共享并逐 seed 比对。原生基模型保持冻结。

组内只更新低频强度，高频沿用段初校准。按采样步数，完整反馈延迟为 96，半衰期为 288。ETTh1 分别为 96 小时和 12 天，Weather 分别为 16 小时和 48 小时。每段重置。在线权重仅接收当前已完整结算的预测。各段、各 seed 先在同一起点上配对，年度或全期按起点数加权。配对区间先平均相同起点的 seed，再按连续段实施长度 96 的移动块重采样。稳定性要求全部 seed 改善、超过半数时段改善、剔除任意单段后仍改善。ETTh1 只有四段，跨时段结论应结合逐段结果。

## 直接核验已有结果

~~~bat
python verify_cross.py
python verify_free.py
python online_ceiling.py --check --workers 3
python cross_ceiling.py ETTh1_DLinear_96 --check --workers 3
python cross_ceiling.py ETTh1_OLinear_96 --check --workers 3
python cross_ceiling.py ETTh1_PatchTST_96 --check --workers 3
python cross_ceiling.py weather_OLinear_96 --check --workers 3
python -m pytest -q test_cross_heads.py test_cross_runtime.py test_cross_geometry.py
~~~

[只读核验入口](../verify_cross.py)检查归档引用和哈希、窗口顺序、模型绑定、配对起点、固定对照与连续边界，并复算主汇总、几何投影和分频加和。上面的五条证书命令额外复查数值求解。回放结果见[运行时核验](runtime.md)，仓库测试输出见[测试记录](tests.txt)。

## 从原生权重重训并评分

建议在副本中复现，保留本目录协议、cuts/protocol.json 和 free/protocol.json。希望实际重训时，从只含这三份协议的新输出目录开始，并保留全部上游归档。已有权重与回执时脚本会核验后复用。重新评分、汇总和绘图会写入文件。时间、设备和序列化差异均可能改变清单哈希。

~~~bat
python verify_online.py
python cross_ett.py
python cross_weather.py
python cross_study.py ETTh1_DLinear_96 ETTh1_OLinear_96 ETTh1_PatchTST_96 weather_OLinear_96
python score_cross.py ETTh1_DLinear_96 ETTh1_OLinear_96 ETTh1_PatchTST_96 weather_OLinear_96
python cross_ceiling.py ETTh1_DLinear_96 --workers 3
python cross_ceiling.py ETTh1_OLinear_96 --workers 3
python cross_ceiling.py ETTh1_PatchTST_96 --workers 3
python cross_ceiling.py weather_OLinear_96 --workers 3
python check_cross_runtime.py
python cross_fixed.py weather_DLinear_96 weather_OLinear_96 ETTh1_DLinear_96 ETTh1_OLinear_96 ETTh1_PatchTST_96
python cross_cuts.py weather_DLinear_96 weather_OLinear_96 ETTh1_DLinear_96 ETTh1_OLinear_96 ETTh1_PatchTST_96
python summarize_cross.py
python summarize_cuts.py
python cross_geometry.py
python free_cuts.py ETTh1_DLinear_96 ETTh1_OLinear_96 ETTh1_PatchTST_96 weather_DLinear_96 weather_OLinear_96
python summarize_free.py
python report_cross.py
python plot_cross_boundaries.py
python plot_free.py
python verify_cross.py
python verify_free.py
~~~

Weather DLinear 已归档的主实验由第一条核验。若需重建该参照，先按[前轮说明](../reports_online/reproduce.md)运行。所有五项都实际运行了补充固定组与连续边界对照。

## 制品和证据层次

工作期间 main 更新到 `b3d8419555abe661ae7b66ebc70e7a29bc45a620`，加入前轮归档。已按实际文件核验新实验依赖。本轮新增文件仍在工作区。135 项测试及 28 项子测试通过。首次区间测试将浮点近似并列误当作精确并列，改用零能量样例检验确定性平局，并保留穷举最优值对照。全自由区间首次回放因 CSV 读回的整型宽度不同中止，统一时钟为 int64 并用相同批量从头复算。无模型选择调整。

- [完全自由的连续边界](free/protocol.json)在前两组结果揭晓后追加。每个任务、时段、seed 和目标通道的计划在本轮对应评分前按历史统计计算。第 4 个边界同时决定线上更新范围。[独立核验](../verify_free.py)逐份从历史重算边界、动作和强度并核验起点。该评分器还复算了要求第 8 列分界的已知方案，对照误差记录在每项 evaluation.json。补充区间实验提供离线滚动评分和计划，尚未接入固定低八列的生产流式接口。

- 每个新增任务下的 policy_lock.json、evaluation.json、ceiling_check.json 分别绑定训练及段初决策、评分和上界。每段 origins.csv.gz 保存配对损失，groups.csv.gz 保存组贡献，evaluation_* 和 ceiling_* 保存统计矩阵和求解证书。[上界口径](ceiling.md)
- 主评分包含 13 个方案。[固定七组补充对照](fixed.md)增加三个方案，共用原权重，核验两个动态参照完整回放。综合表包含 16 个方案。见[汇总锁](summary_lock.json)、[逐时段逐 seed](by_fold_seed.csv)和[稳定性](stability.csv)。
- [连续边界补充协议](cuts/protocol.json)在查看部分主结果后登记。每目标、每段、每 seed 用历史收益选择四个连续低频组和三个连续高频组，固定第 7 与第 8 列之间的边界。各任务 cuts 子目录含边界、计划、选择和评分回执。[补充汇总](cuts/summary.csv)和[边界统计](cuts/boundaries_summary.csv)用于探索。上述补充策略超出主实验事后联合上界的原始集合。
- [几何明细](geometry.csv.gz)、[槽位](slots.csv.gz)、[分组距离](distances.csv.gz)和[分频贡献](band_by_fold_seed.csv)由已执行计划和观测收益矩阵复算。低频列在组内可旋转，投影算子用于比较不同方案或时段的实际子空间。
