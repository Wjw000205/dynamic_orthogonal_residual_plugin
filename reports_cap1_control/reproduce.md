# 复现与复核

在仓库根目录使用训练环境 Python 3.10.19、PyTorch 2.5.1+cu121 和同型 CUDA 设备。文件身份见 manifest.json，基线为 8235a7842df59bf7732713b3c3a2191047e1df09。先对交付目录做只读哈希核验。以下为 PowerShell 命令。

~~~powershell
$py = 'C:/Users/33932/.conda/envs/my_fram/python.exe'
& $py -c "from pathlib import Path; import json,hashlib; p=Path('reports_cap1_control'); m=json.loads((p/'manifest.json').read_bytes()); assert all(hashlib.sha256((p/k).read_bytes()).hexdigest()==v for k,v in m['files'].items()); assert all(hashlib.sha256(Path(k).read_bytes()).hexdigest()==v for k,v in m['sources'].items()); print('SHA OK')"
~~~

已有完整制品时，直接读取 validation_report.md、paired_summary.csv、paired_effects.csv。逐样本计算可从 origin_metrics.csv.gz 按 split、seed、origin 对齐。同一批新样本现已观察，后续复算保留其身份。重新执行评分会写入新的耗时及压缩文件，若需保留首次回执，请在副本中复现。

~~~powershell
& $py audit_cap1_control.py
& $py -m unittest -v test_coordinate_readout
& $py verify_cap1_control.py
& $py score_cap1_control.py
& $py report_cap1_control.py
~~~

训练入口为 `fit_cap1_control.py`。仅在独立复现实验或取消故障后的缺失作业中使用，顺序是先 audit，再 fit，再 verify、score、report。已有 best.pt 时入口核验完整 101 条 trace、最佳轮和 2,400 步并跳过优化；缺失 selected 时从 best 重做选择。fit 的依赖不生成任一 fresh split。训练前 protocol.md 和 resolved_configs.json 必须已锁定。保留每次尝试的目录和回执，协议或哈希不符时核对固定提交，不以近似制品替代。

- source_audit.json 给出原归档复算与文件核验；runs/{seed}/cap1_fixed/matching.json 绑定源、样本、缓存、初始网络、批序和训练代码。best.pt 含最佳权重、原始训练回执和完整曲线，selection.json 绑定所选权重和 gate。
- readout_spectrum.json 对每个状态遍历全部 512 个 S_select 输入，包含实际路由计数，记录有效行秩与条件数。frozen_checks.json 记录逐项冻结哈希、旋转、梯度和换基检验。parity.json 给出每制品每 split 的前向与风险分解误差。
- admitted.json 在打开新留出前固定纳入列表，pre_holdout.json 保存此前已观察回放的检查。score_receipt.json 绑定实际新样本哈希。旧 development 随训练 seed 不同，两个 fresh split 各自在所有模型间共用。
- systems.csv 为逐 seed 的系统均值。origin_metrics.csv.gz 的 omission 是 μ 对原联合空间的遗漏，observed_union_omission 对观测 R 计算。raw/gated_coefficient_error 以同一原联合空间投影 μ 为目标，gate 关闭时已执行修正为零；噪声交叉项带符号。branch_metrics.csv 按 mode 和 slot 分开记录实际收益及固定其他输出时的删除检验。
- costs.csv 含训练与当前评分计时；scoring_costs.csv 保留每 split 耗时及固定计时规则的原始重复。历史成本来自对应回执，空缺写 unknown。静态的后续假设见 next_stage_design.md。

