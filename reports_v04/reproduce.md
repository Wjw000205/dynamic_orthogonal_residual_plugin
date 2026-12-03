# 复现

工作目录为仓库根目录。使用带 CUDA 的 v03 环境（实际库版本见 v04_manifest.json），Git 需能读取参考提交。三个 vendor checkout、reports/ 的本地原生缓存、冻结 checkpoint 及 reports_v03/ 的真实权重均须可读。Python 入口不启动训练。以下顺序在同一台机器执行，三个 benchmark 进程串行运行，避免共享 GPU 作业影响比较。

```powershell
$py = 'C:/Users/33932/.conda/envs/my_fram/python.exe'
& $py evaluate_v04.py
foreach ($model in 'DLinear','OLinear','PatchTST') {
    & $py benchmark_v04.py $model
    if ($LASTEXITCODE) { throw "Benchmark failed for $model" }
}
& $py report_v04.py
```

科学流程按原始三份 seed 生成 fit/geom/select/test，在各自完整 split 内保持 origin 对应关系。首次计算每套冻结候选的 proposal 缓存，随后按 cache.json 校验候选、配置、输入、origin 及数据文件哈希。G 发现标识只依赖 G 数据、G 候选、路由和配置。S_select 只为每个 K1 写入自己的选择。K0 不借用旧 gate。K2/K3 使用生成器状态；K3 固定每状态四条方向，平局取编号最小的 head。读取 checkpoint 使用 weights_only=True 与严格 state_dict。不调用训练型加载器。

CPU 回归命令如下。旧 causal_batch_and_frozen_native fixture 内含 AdamW.step()，本轮遵守零优化步预算，保留其 v03 回归记录；原生冻结 checkpoint 校验和实际推理单独执行。

```powershell
$env:CUDA_VISIBLE_DEVICES = '-1'
$env:OMP_NUM_THREADS = '1'
& $py -m unittest -v test_v04 test_v03 test_v02 test_protocol.ProtocolTests.test_split_integrity test_protocol.ProtocolTests.test_indefinite_operator_identity_and_compression test_protocol.ProtocolTests.test_zero_rank_gate_fallback_and_shapes test_protocol.ProtocolTests.test_orthogonal_attribution_and_scalar_edits test_protocol.ProtocolTests.test_gauge_and_descriptor
```

## 证据索引

- artifact_audit.json、resolved_configs.json、candidate_baseline_replay.csv 记录权重和 encoder 身份、路由 context、四个 split、存档复原及实际训练轮数。
- synthetic/ 保存六个候选输出缓存及其绑定记录、18 个经独立 S_select 选择的 K1 制品。K0/K2/K3 的 selection 为空。
- mechanism_results.json 的每行含学得/真实 frame 来源、各状态支持及秩、原候选逐头信号误差、实际与 raw 修正指标、oracle 分解。paired_effects.csv 区分 decoder 与 frame 比较。
- bench/ 保留逐制品、五轮和十二次计时原始值；inference_costs.csv 含测量路径、峰值及增量显存；prepare_costs.csv 含源对象常驻和构建峰值；cost_summary.csv 按制品配对，独立标注 OFF fixture。
- real_parent_child_summary.csv 的统计对象是同一 checkpoint、候选、目标、尺度、origin 和总秩预算的两个方法；历史与当前时间字段分别记录。fixed_dct seed 2028/2029 的当期延时为空，属于预定范围之外。
- 本轮没有正式独立确认区间。ETTh1 全部结果沿用 observed development 定义。未运行新训练、重训 Direct、新路由或更多数据集/预测长度。
