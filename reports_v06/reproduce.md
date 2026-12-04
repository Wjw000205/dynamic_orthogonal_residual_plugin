# 复现与证据索引

在仓库根目录，使用原 v05 环境及三份 reports_v05/runs/{seed}/dct/SPACE_MATCHED.pt。验证入口还读取上版结果作为回放基准。命令默认写 reports_v06/；重做实验请使用独立工作树。一次完整新训练只有六个作业。

~~~powershell
$py='C:/Users/33932/.conda/envs/my_fram/python.exe'
& $py verify_v06.py
& $py train_v06.py
& $py evaluate_v06.py
& $py audit_v06.py
& $py report_v06.py
~~~

已有 best.pt 时直接从 evaluate_v06.py 开始即可重选 gate、重做 G 搜索和评分。best.pt 原子保存完整未门控模型、最佳轮选择和 101 行 trace；receipt.json 校验文件 SHA。selected.pt 为新绑定的可部署制品，partition/selected.pt 为派生制品。训练和评分在独立进程执行。新模型可使用 ComponentPlugin.load 或 Plugin.load，旧模型继续使用 Plugin.load。prepare_inference() 要求对应的 bound selection 和 eval FP32。

~~~powershell
$env:CUDA_VISIBLE_DEVICES='-1'
$env:OMP_NUM_THREADS='1'
& $py -m unittest -v test_component_v06 test_v05 test_v04 test_protocol
~~~

- protocol.md 锁定预算、选择、用途和比较。architecture.md 给出接口、变换性质、损失及其前提。
- structural_checks.json、tests.log、collision.json 区分结构 fixture、旧制品回放和受控输入碰撞。test_component_v06 的零读出搜索 fixture 允许接受合并，使用自包含数据，不进入真实实验表。
- results.csv 每行一个开发系统。origin_losses.csv 给出对应制品的全部 768 个 origin 和逐样本损失。paired_effects.csv 为同 seed 同 origin 的父减子差。raw_union_omission 是观测残差 R 的联合空间外能量，raw_signal_error 使用事后无噪声均值 μ。不要将这两种口径混用。
- state_usage.csv 分开状态、结构非空数、总秩和实际输出非零数；slot 编号只在该制品的当前归属内有意义。component_metrics.csv 同时给出有符号收益、负样本数、能量与固定删除贡献，空槽有单独计数。feature_rank.csv 在实际非空槽统计每目标通道 QᵀZ 的数值秩，阈值为 64×FP32 epsilon×最大奇异值。
- 每个 partition/search.json 保留实际样本支持、起点、全部编辑评分、接受轨迹和用时。评分为状态内逐 origin 平均完整 raw MSE 加 0.001×非空组件数。未采用更短块、额外 seed 或 development 标签选择分组。
- training_curves.csv、costs.csv、deployment_latency.csv、memory_profile.csv、lineage.json、pair_audit.json 和 manifest.json 给出成本和身份。cache_once_per_seed_s 在各系统行中重复引用同一次缓存构建。训练时间列单独扣除验证，派生模型不新增 optimizer step。score.json 的原次计时与 deployment_latency.csv 的发布前复测分别保留，延时均含 CPU 工作、GPU 同步，批量 64，冻结 B 已给定，未运行真实基模。
- 未运行真实基模训练、真实数据评估、新独立区间、head128 或候选 token encoder。没有缺失最佳权重或未完成配对。
