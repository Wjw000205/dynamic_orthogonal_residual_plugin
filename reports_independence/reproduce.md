# 复核路径与执行环境

审计起点 bf805d4ef393fc0fd5992ae8230fa2279edd3197。运行仓库根目录，本轮本机 Python 环境为 C:/Users/33932/.conda/envs/my_fram/python.exe，PyTorch 2.5.1+cu121、CUDA 12.1、RTX 4070 Ti SUPER。manifest.json 给出本次实际源码与产物的 SHA-256。审计与理论见 audit_and_theory.md，预先锁定的配置与比较见 protocol.md。以下为 PowerShell 命令。

~~~powershell
$py = 'C:/Users/33932/.conda/envs/my_fram/python.exe'
& $py -c "import json,hashlib; from pathlib import Path; p=Path('reports_independence'); m=json.loads((p/'manifest.json').read_bytes()); assert all(hashlib.sha256((p/k).read_bytes()).hexdigest()==v for k,v in m['files'].items()); assert all(hashlib.sha256(Path(k).read_bytes()).hexdigest()==v for k,v in m['sources'].items()); print('SHA OK')"
& $py -m unittest -v test_independence test_component_v06 test_coordinate_readout test_v04
~~~

首次运行的顺序如下。已有 best 和 selected 可直接执行验证、评分或报表；训练入口会核验已有 best 的哈希、配置、批序和选择来源。以下命令会更新相应输出，若要保留首次计时和压缩文件的精确 SHA，请在副本中复算。

~~~powershell
& $py diagnose_independence.py
& $py probe_core_encoding.py
& $py fit_independence.py
& $py score_independence.py
& $py verify_independence.py
& $py report_independence.py
~~~

训练入口复用 train_v06.source、cache、train 和 evaluate_v06.select_and_export。每 seed 的 start.json 含父制品 SHA、冻结配置、数据与缓存 SHA、活跃槽、网络宽度、初始权重身份与当时的源码哈希；best.pt 包含全部 101 个候选记录，receipt.json 和 selection.json 绑定权重与 gate。curves.csv 汇总 606 条记录。A 与 corrected CAP1 的原训练回执位于 reports_coefficient_fix 和 reports_cap1_control。历史 v05 属于不同训练路径。正式训练 6 项共 14,400 步，6 项完成，失败 0，未完成 0；副本干预另有 234 次单步 SGD 与 18 次单步 AdamW，均只测影响，不进入选择或评分。单元测试的更新只作用于夹具。D 在本轮预先决定留作后续。未执行真实基模训练、真实数据评价、超参扫描与跨数据集检验。

score_independence.py 先加载全部 15 个固定制品，核对最佳权重、gate、依赖指纹、已有训练预算及缓存来源，写入 admitted.json，之后才调用新数据 seed 619872019。三份 development 随训练 seed 变化；一份 fresh 被所有模型共用，已观察后的重放沿用该身份。score_checks.json 含数据 SHA、各项数值契约及历史回放差。training.csv 的时间来自对应实际回执，timing.csv 保存 12 个运行原始值；systems.csv 含 split 评分时间，start.json 与 selection.json 含缓存及选择导出时间。

梯度与更新表标识 seed、scope、state、batch 和槽。mixed 的 state=−1 表示混合批。梯度为单槽的损失对全部共享预测参数的梯度，分母使用该批 NHC。norm_share 是各范数之和中的份额，projection_share 是梯度在总梯度方向上的有符号贡献。零范数不计算余弦。one_step.csv 的 loss_change 为更新后减更新前，在同批重新评价；不同诊断批的权重相等。mean_update_matrix_micro_mse.csv 对三个 seed 的混合批取均值。private_isolation.csv 记录新制品单槽干预对各槽的绝对变化。geometry_detail.csv 的非对角行是跨槽正交检查，对角行是活跃候选与其投影外部分的能量和。coverage.csv 的 energy/inside/outside/raw/gated 是系统值，在各槽行重复；target_energy/prediction_error/gain 才逐槽相加。
