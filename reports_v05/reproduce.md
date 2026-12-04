# 复现与审计

从仓库根目录运行。使用已有 my_fram 环境、原始 v0.3 输出头和 v0.4 K1_multi 制品。协议、初次执行故障和重放授权记录见 protocol.md。无需真实基模和真实数据缓存。此轮没有新的真实数据或独立确认结果。

```powershell
$py = 'C:/Users/33932/.conda/envs/my_fram/python.exe'
# 仅全新重做科学训练时执行下行；将重新进行 12 个 100 轮输出头作业。
& $py adapt_v05.py
# 已有 reports_v05/runs 时可从此处开始，只评分，不启动优化器。
& $py evaluate_v05.py
& $py checks_v05.py
& $py figures_v05.py
& $py report_v05.py
```

单独运行 CPU 回归。为保留原始证据，建议在本地独立 worktree 重做训练或改写产物。报告对应的执行环境在 v05_manifest.json。

```powershell
$env:CUDA_VISIBLE_DEVICES = '-1'
$env:OMP_NUM_THREADS = '1'
& $py -m unittest -v test_protocol test_v04 test_v05
```

文件按用途分组。

- runs/<seed>/<decoder>/source.json 绑定旧候选、旧 frame、样本和内存缓存。每个训练组的 .json 记录所有 101 次 S_select 评分、选择理由所需的数值、随机流与更新次数；同名 .pt 为已重新绑定选择的冻结系统。原样对照直接引用 v04 文件。
- results.json/csv 的行是系统。raw_*、gated_* 分别对应门控前和实际执行的几何。active_heads_histogram 顺序为零、一、二、三支。branch_metrics.csv 按所有 origin 的平均收益及仅活跃样本上的收益分别列出；未训练的参考组训练样本计为零。
- paired_effects.csv 中 parent=FULL_MATCHED、child=SPACE_MATCHED 是主效应，值为前者减后者。其余两类配对是开发期参考。state_usage.csv 的 reasons 顺序为普通、OOD、低支持、零秩。OOD 与低支持的独立触发计数另列。
- space_checks.json 保存逐系统/口径的最大绝对元素误差、单样本 Frobenius 范数误差、按参照量归一的相对范数和零分母计数。跨空间泄漏的参照量是输入分量范数；内积的参照量是两分量范数之积。Gram 只对非空联合空间核验，空空间单列。fixture_checks.json 仅用于实现覆盖，不进入科学表。
- figures/all_executed_states.pdf 含六组几何各五个状态的首个实际开发 origin（包括回退状态）。figure_samples.json 保存每条作图曲线及实际 origin，first_prespecified_origin.png 是第一页。
- attempts_initial/ 保存 2027 首次尝试的原始日志和错误；这些错误来自评分导出接口，并非发现非有限训练损失。额外计算与正式作业分开列在 manifest 中。没有保留下来的中断作业精确步数和耗时，不作估计。
