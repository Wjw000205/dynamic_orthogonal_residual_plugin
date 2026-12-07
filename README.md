# 动态正交残差预测插件

**首次复核实验**，请在仓库根目录依次运行以下命令。Windows 上如检出路径较长，可在克隆时使用 `git clone -c core.longpaths=true --recurse-submodules`。两个恢复脚本分别重建 Weather OLinear 预测缓存和早期配对结果，按原实验记录核验 SHA-256，并保留已有文件。

```sh
git submodule update --init
python cross_archive.py
python gain_archive.py
```

**固定正交分组的最新滚动实验** · [方向校准、独立退出与中频专家](reports_direction/README.md) · [逐 seed 对照](reports_direction/tables.md) · [训练与在线推理](reports_direction/methods.md)。本轮采用完整 96 维 DCT 及上一轮分组，以下早期模型的秩限制只适用于对应版本。

在冻结的官方预测后叠加三个可带符号的修正。候选网络只读合法历史与基模预测。对每个状态，三个时间子空间互相正交，在所有输出通道间共享。总时间秩上限为 8，允许零秩，也允许一个候选占用全部方向。平方误差贡献在完整预测窗口的标准化坐标上核算。



## 固定联合空间的系数读出

**连续融合与神经专家匹配** · [五项重训与漏开诊断](reports_blend/README.md)。保留原动作时，连续融合降低了五项任务的平均 MSE。全面重选专家在 ETTh1 上损失更大。追加的保守复核在四项任务上稳定优于上轮可变 K 硬判断，尚未超过此前动态方案。见[逐 seed 结果](reports_blend/targeted/tables.md)、[推理](reports_blend/runtime.md)与[复现](reports_blend/reproduce.md)。

**可变 K、独立选型与逐组更新** · [五项重训和稳定性诊断](reports_k/README.md)。允许全部分界和组数变化后，实际 K 为 1–45。新版在两项任务上稳定优于同规则固定分组，但五项均落后于原动态混合方案。另见[逐 seed 表](reports_k/tables.md)、[边界复现约束](reports_k/persistence/stability.csv)和[推理说明](reports_k/runtime.md)。

**更换基模与数据集** · [正交分解区间和稳定性对照](reports_cross/README.md)。覆盖 Weather 与 ETTh1 上五个组合。放开全部六个分界后，四项稳定优于基模，一项稳定优于固定七组。见[分界与配对区间](reports_cross/free/comparison.svg)、[逐 seed 结果](reports_cross/tables.md)和[复现说明](reports_cross/reproduce.md)。

**2025 年低频在线校准** · [滚动实训与稳定性诊断](reports_online/README.md)。在 46,961 个新起点上，在线限岭相对原限岭在 9 个月改善，三个 seed 全年均改善。按旧月度参照多兑现约 2.89 个百分点。另列适用于在线方案的上界、[逐 seed 结果](reports_online/tables.md)和[带延迟结算的推理入口](reports_online/runtime.md)。

**2024 年分频校准实训** · [不确定性、跨时段稳定性与修正过大诊断](reports_cal/README.md)。在 47,039 个新起点上，动态方案多兑现约 5.93 个百分点，校准后的限岭方案达到约 68.8%。改善集中在 9 月，复杂校准尚未稳定胜过常数收缩。见[逐月和逐 seed 结果](reports_cal/tables.md)、[推理入口](reports_cal/runtime.md)和[复现说明](reports_cal/reproduce.md)。

**2023 年连续收缩实训** · [跨月校准、专家重选与连续收缩](reports_soft/README.md)在 50,985 个新起点上将旧动态 MSE 从 0.304807 降至 0.300908。统一连续上界下的兑现率从约 42.27% 提高到 52.19%。同规则固定分组均值略好，限岭重选取得最低 MSE。另附[真实缺段回顾](reports_soft/historical_missing/README.md)、[逐 seed 评分](reports_soft/tables.md)和[推理入口](reports_soft/runtime.md)。

**2022 新月份实训** · [多时段收益矩阵动态正交分解](reports_gain/README.md)按月和目标自适应选择分组、秩、专家与开关，保留全部高频候选。Weather DLinear 全年 44,338 个起点上，主模型 MSE 改善 2.51%，兑现同池事后最优收益约 23.83%。去掉额外开关的固定分组取得更低的平均 MSE。[逐 seed 和月度对照](reports_gain/tables.md) · [推理接口](reports_gain/runtime.md) · [复算步骤](reports_gain/reproduce.md)

[正交分组收益与上界](reports_adaptive/ceiling/README.md)枚举 128 种连续切分，复算原双 TCN 的最优正交开关，并给出固定八维空间内多候选任意旋转的数值上下界。分别报告仅使用历史信息的结果和读取评价标签的事后参照。

[低频细分与高频保留实验](reports_adaptive/frequency/README.md)核算真实残差频谱。固定原秩时，三头 TCN 未稳定胜过双头。在另一套 8 维低频空间中，分别选择正则和开关改善了岭回归。附逐频带收益、六折权重及推理入口。

后续[独立训练和残差拆分审计](reports_adaptive/split_audit/README.md)复核了逐头梯度、独立选轮和按路由隔离权重。保持联合空间和秩不变时，重新分配水平与形状方向改善了原双 TCN。按目标通道选择预测器也显示收益。异构时间子空间匹配仍需新时段验证。

Weather 2021 年 7–12 月已完成自适应 K、异构预测器与逐子空间开关的六折实训。相对固定两组的改善主要来自合并为一组。异构匹配未显示稳定增益，逐组开关改善 MAE 但牺牲部分 MSE 收益。[实验与归因](reports_adaptive/README.md) · [逐 seed 结果](reports_adaptive/tables.md) · [单组补充对照](reports_adaptive/posthoc_k1.md) · [复现与推理](reports_adaptive/reproduce.md)

Weather 同站 2021 年 2–6 月的五折滚动实训已比较仅径向、仅切向、联合和同预算 MLP。三 seed 均未出现五个月持续正收益的分支；仅切向的平均 MSE 在插件中最低，冻结 DLinear 的全期平均 MSE 更低。[逐 seed 结果与方向分解](reports_weather_split/README.md) · [复现命令](reports_weather_split/reproduce.md)

Weather 的独立有界交互版本在原失败批次上通过了同权重复核。三个种子均完成原学习率重训，但验证仍选回初始头；多时段门控在后续评价时全部关闭。[修复、同预算对照与时间校准](reports_weather_stability/README.md)

正式版本 `oci-v2.0` 提供按实体通道 ID 加载的角色编码器、冻结特征 MLP 和完整交互模型。在共同强锚点上，跨组件细化未能稳定超过普通残差读出；四个真实任务现有正式拟合和开发集测试结果，含负收益与 Weather 的数值恢复记录。[本轮报告](reports_oci_v2/README.md) · [正式 API 和复现](reports_oci_v2/reproduce.md) · [迁移误差](reports_oci_v2/migration.csv)

[OCI-Net 完整诊断与两轮独立确认](reports_oci/diagnosis/README.md) 定位了跨通道混合对角色信息的损失。保留通道角色的诊断变体在两个新合成确认集上分别消除 CAP1 信号系数误差的 78.79% 和 77.38%；第二个确认集上，同一冻结特征的简单 MLP 进一步降低了误差。

独立的 **OCI-Net（正交系数交互网络）** 使用自己的历史编码器和两层跨组件系数交互，版本为 `oci-v1`。固定几何的首轮合成实验中，完整模型未达到相对 CAP1 的系数误差减半目标，近等参数的时间场 MLP 表现更好。[完整对照与消融](reports_oci/README.md) · [训练及推理命令](reports_oci/reproduce.md) · [实际网络图](reports_oci/architecture.md)

可选的 `component-coordinate-v1` 在相同的八维联合空间上给读出提供完整时间坐标。固定与可学习旋转均有从头匹配训练的 CAP6 制品；既有制品保持各自版本。下例加载 2027 的可旋转制品，返回实际执行的分量与预测。

~~~python
from plugin import Plugin

model = Plugin.load("reports_coefficient_fix/runs/2027/rotated/selected.pt").eval()
out = model.prepare_inference()(X, B, return_aux=True)
~~~

[修正报告](reports_coefficient_fix/validation_report.md) · [配对协议](reports_coefficient_fix/protocol.md) · [复现及坐标公式](reports_coefficient_fix/reproduce.md)

[组件学习独立性实验](reports_independence/validation_report.md) · [八维空间覆盖与系数符号、幅值诊断](reports_residual_sign/README.md)

## v0.6 共享组件预测

v0.6 在已有联合时间空间内学习 Cayley 旋转，以共享网络按组件投影预测修正。组件槽位独立于三个输入视图。三个合成开发 seed 的 CAP1 / CAP6 平均 MSE 为 0.183393 / 0.046523；旧 v0.5 DCT SPACE 回放为 0.029201。

已选择的 v0.6 制品可沿用 Plugin.load。以下示例假定 X 和 B 已按制品的通道、目标和尺度准备。

~~~python
from plugin import Plugin

model = Plugin.load("reports_v06/runs/2027/GROUP_CAP6/selected.pt").eval()
predictor = model.prepare_inference()
out = predictor(X, B, return_aux=True)
prediction = out["prediction"]
executed_components = out["components"]
~~~

[开发结果](reports_v06/validation_report.md) · [接口与理论条件](reports_v06/architecture.md) · [训练与评分复现](reports_v06/reproduce.md) · [后续 token encoder 设计](reports_v06/token_encoder_design.md)

## v0.3 机制证据

[验证报告](reports_v03/validation_report.md) · [预注册协议和追加记录](reports_v03/protocol.md) · [决策表](reports_v03/decision_table.csv) · [理论与证据边界](reports_v03/theory_v03.md)

基线提交为 `09faee7`。新代码在本地研究分支使用现有原生 checkpoint、float32 缓存和冻结候选。输入身份、目标顺序、尺度、上游标签用途、训练与选择区间见 `reports_v03/provenance.json`。每个真实基模只有一份原生 checkpoint。实际测试标签用于 observed-development 评分，不提供新的独立确认。

复现命令在项目根目录执行。完整研究从原缓存开始，需要 v0.2 各任务的 `proposals/{geom,select,test}.npy`；仅有受版本控制文件时，可按 v0.2 的 collect 路径从匹配的冻结候选重建这些数组并校验 provenance 中的 SHA。重现旧基模缓存可用临时独立检出及 v0 的原生导出入口，避免覆盖任何历史实验。下列命令的论文结果及新权重只写 reports_v03。

~~~powershell
$py = "$env:USERPROFILE\.conda\envs\my_fram\python.exe"
& $py -u regress_v03.py
& $py -u blocks_v03.py
foreach ($m in 'DLinear','PatchTST','OLinear') {
    if (Test-Path "reports_v03/parity/$m.json") {
        & $py -u audit_v03.py $m --reuse-native
    } else {
        & $py -u audit_v03.py $m
        & $py -u audit_v03.py $m --reuse-native
    }
}
# 下列命令重做小型合成实验。复核已交付数字可以直接从 router_parity 步骤开始。
& $py -u mechanism_v03.py
& $py -u regression_cases_v03.py
& $py -u router_parity_v03.py
& $py -u head_costs_v03.py
& $py -u development_v03.py
& $py -u verify_controls_v03.py
foreach ($m in 'DLinear','PatchTST','OLinear') {
    & $py -u development_v03.py --benchmark $m
}
& $py -u stability_v03.py
& $py -m unittest -v test_protocol test_v02 test_v03
& $py -u report_v03.py
& $py -u writeup_v03.py
~~~

新部署载入示例：

~~~python
from plugin import Plugin
p = Plugin.load("reports_v03/real/DLinear/2027/legacy/routed_single_cross.pt", expected=manifest)
forecast = p(x, base_pred, return_aux=False)
explanation = p(x, base_pred, return_aux=True)
~~~

普通加载旧权重只继承几何，实际修正保持关闭。独立历史复算入口 `Plugin.load(path, expected=manifest, legacy_replay=True)` 标明 `LEGACY_REPLAY_UNBOUND`。对新对象用 `select(base_losses, raw_losses, selection_origins)` 写入逐 origin 风险选择结果。生效依赖变化会拒绝旧绑定。确认 API 使用显式上游用途清单和固定权重，本轮没有可运行的真实外部确认任务。合成收益策略可由 `FrozenActionRouter.load(folder, "linear_gain")` 加载，预测只读历史与基模输出。

## v0.2 开发验证

v0.2 以 `409277e9` 为基线，使用原 ETTh1 H=96 基模 checkpoint 和逐 origin 缓存。方法矩阵、数据用途、随机流和父子确认预案在 [实验锁定文件](reports_v02/design.md)。已观测的旧 test 统一作开发分析。全量逐行结果在 [v0.2 报告](reports_v02/validation_report.md) 和 [决策表](reports_v02/decision_table.csv)。

在已有缓存的仓库根目录执行下列 PowerShell 命令。依赖与 v0 相同，模型分别在隔离进程中进行原生校验。若从仅含 Git 跟踪文件的检出开始，先按旧版 README 的 `native.py --export` 步骤从匹配数据和权重重建缓存，或挂载已校验的缓存。真实开发命令不训练基模。

~~~powershell
$py = "$env:USERPROFILE\.conda\envs\my_fram\python.exe"
& $py -m unittest -v test_protocol test_v02
& $py -u study_v02.py --stage audit
& $py -u null_v02.py
& $py -u factorial_v02.py
& $py -u study_v02.py --stage real
foreach ($m in 'DLinear','PatchTST','OLinear') { & $py -u verify_v02.py $m }
& $py -u deployed_math_v02.py
& $py -u report_v02.py
& $py -u writeup_v02.py
~~~

`settings.Config` 定义有效参数。候选、直接对照、路由和几何共享此对象。identity-aware cross 的 ID 由任务 manifest 内的输入列顺序定义。显式传入按重排后列顺序排列的 `channel_ids` 和正确的目标索引可推理同一实体数据。完整 aux 包含实际与原始分量；仅预测接口可跳过关闭的分支。v0 权重可通过 `Plugin.load(path, expected=manifest)` 校验加载。

旧版源码与以下历史命令对应 `409277e9`，历史结果保存在 reports。v0.2 的新输出单独写入 reports_v02。每个真实任务的 receipt 校验影响运行的源码、完整配置、旧候选、缓存、各产物哈希。逐样本 float32 候选缓存在各任务的 proposals 目录。

## 安装与官方来源

实际环境为 Windows、Python 3.10、PyTorch 2.5.1+cu121。使用 Git for Windows 的 Bash 展开官方脚本的变量与数组。三个官方仓库保存在 vendor 下，在独立 Python 进程中加载。新环境可按以下命令准备。

~~~powershell
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements.txt
git clone https://github.com/cure-lab/LTSF-Linear vendor/DLinear
git -C vendor/DLinear checkout 0c113668a3b88c4c4ee586b8c5ec3e539c4de5a6
git clone https://github.com/yuqinie98/PatchTST vendor/PatchTST
git -C vendor/PatchTST checkout 204c21efe0b39603ad6e2ca640ef5896646ab1a9
git clone https://github.com/jackyue1994/OLinear vendor/OLinear
git -C vendor/OLinear checkout f168e01a3e0e316ad98330b5e77afed1f77b0af5
~~~

| 基模 | ETTh1 官方脚本（相对于各自仓库）| H=96 时 L | 原生 seed |
|---|---|---:|---:|
| DLinear | scripts/EXP-LongForecasting/Linear/etth1.sh | 336 | 2021 |
| PatchTST | PatchTST_supervised/scripts/PatchTST/etth1.sh | 336 | 2021 |
| OLinear | scripts/OLinear/ETTh1_orthoLinear.sh | 96 | 2023 |

每个任务的 provenance.json 保存 Git SHA、实际参数、数据与 checkpoint 的 SHA-256、硬件及基模训练时间。resolved_configs/native.json 来自原生实验对象。插件配置另存于 seed_*/resolved_configs/plugin.json。训练保留官方优化器、损失、学习率、L、H、batch、epoch、验证和早停规则。Windows 使用零个子进程加载数据。运行目录、数据根目录、日志路径单独设置，OLinear 关闭复制源码的选项。

三个原训练器均在每轮旁路评估 test。native.py 屏蔽该监控，保留验证过程，并仿照非 shuffle 的 DataLoader 消耗一次 CPU base seed。日志中的 Test Loss: nan 表示此处没有取标签。选定 checkpoint 后退出训练入口，统一导出。OLinear 的 forecast forward 仅使用 x，其训练器传入的 batch_y 解码参数被移除，监督损失仍使用原标签。

ETTh1 原表长于官方实际使用的 14,400 行。直接对整表取 60% 会跨越第 8,640 行的训练边界。OLinear 仓库未附 ETTh1 矩阵，本实现用原 notebook 前两节、相同矩阵计算和特征分解，显式截到官方训练末端，单独记录矩阵哈希。这是训练范围修正，不能据此声称逐位复现作者权重。Weather 的 OLinear 使用仓库提供的文件，并核对训练段重算矩阵。其 OrthoTrans 与插件的收益空间分别拟合。

## 运行

以下命令在项目目录中执行。已有匹配的 checkpoint 可直接从导出步骤开始。数据文件名应与选定的脚本一致。当前启动器覆盖 ETTh1、weather、electricity 中原生脚本实际提供的 H。

~~~powershell
$py = "$env:USERPROFILE\.conda\envs\my_fram\python.exe"
$data = 'F:\Python program\MoELoss - 20260401\data\ETTh1.csv'
& $py test_protocol.py
& $py synthetic.py
& $py synthetic_end_to_end.py
foreach ($model in 'DLinear','PatchTST','OLinear') {
    & $py native.py $model $data --horizon 96
    & $py native.py $model $data --horizon 96 --export
    & $py experiment.py "reports/ETTh1_$($model)_96" --seeds 2027 2028 2029
    & $py native.py $model $data --horizon 96 --verify
    & $py direct_control.py "reports/ETTh1_$($model)_96"
    & $py diagnostics.py "reports/ETTh1_$($model)_96"
}
& $py summarize.py
~~~

本仓库的官方依赖通过 Git submodule 固定版本。检出本 PR 后执行 `git submodule update --init --recursive` 即可，无需再次 clone 三个上游。仓库随附 ETTh1 已选定的基模与插件权重。从这些权重复核时，跳过上述命令中不带 --export 或 --verify 的基模训练步骤。提供的 ETTh1 CSV 的 SHA-256 为 `f18de3ad269cef59bb07b5438d79bb3042d3be49bdeecf01c1cd6d29695ee066`。大体积逐窗口预测和候选缓存可在本地重建。验证报告及所有表格从 [ETTh1 验证报告](reports/validation_report.md) 开始阅读。

Weather 和 Electricity 用各自的 CSV 与对应的 reports 目录。Weather 的 OLinear 可直接传 vendor/OLinear/dataset/weather/weather.csv。大通道数 PatchTST 可先运行 native.py 的 --memory-profile，在 meta 设备上记录自动微分保存的不同存储大小。该值不含完整反向传播峰值。GPU 延时与峰值记录依赖硬件、batch 和同时运行的作业。

## 校准、尺度与比较

已核对公开 ETTh1.csv 的 SHA-256 与本次使用的文件一致，可从 [ETDataset 的 ETTh1 数据文件](https://raw.githubusercontent.com/zhouhaoyi/ETDataset/main/ETT-small/ETTh1.csv) 获取。

主协议为 official_backbone_with_labeled_posthoc_calibration。基模已经用官方 val 选 checkpoint，然后将原 val 按时间切为 50%、25%、25%。分别用 P_fit 拟合三个候选及路由，用 G_geom 拟合空间和集成，用 S_select 选择候选 epoch 与各方法的总体部署开关。普通残差 MLP 用 P_fit 和 G_geom 的合法窗口并集训练。所有方法共享相同 checkpoint 与标签预算。测试一次冻结评估，归因在预测后读取标签。

先切原始时间区间，每个未来窗口完整包含在其所属区间，历史允许向前回看。128/64/64 是窗口数下限，并单列非重叠块数。ETTh1 的 H=96 在三段分别有 1,345、625、625 个窗口及 15、7、7 个非重叠块。高度重叠使独立样本置信区间失效。官方 val 同时参与基模选择和插件拟合，比较需要额外的验证标签。官方测试规则仍适用，特别是 PatchTST 的 drop_last。Weather 有一条重复训练时间戳，原生训练保留两行，校准及测试历史/目标区间检查唯一性。

缓存以数据版本、目标顺序、L/H、基模版本与配置、checkpoint、标准化器、split 及 origin 定位。缓存文件保存原生训练尺度上的时间线、时间戳、日历特征和 float32 预测。目标按 origin 从同一时间线恢复。加载拟合任务时验证文件哈希。研究使用标准化 MSE 和 MAE。若需要原单位曲线，预测乘尺度加均值，各分支修正只乘尺度。

## 模型与校验

plugin.py 中 local 读取最近 96 点及差分，long 读取 16 个时间 bin 的均值和标准差，cross 用每通道历史摘要和 DeepSets 均值池化。C=1 时 cross 没有额外跨通道信息。三个独立的小型 decoder 共享跨通道权重。候选不读取空间。本版保留日历接口，候选和路由实际只用历史和基模预测。origin 仅用于数据核对。

收益矩以 float64 分批累计，包含交叉项与负的候选二阶项。局部估计按 n/(n+128) 收缩，τ 为全局基模 MSE 的 0.001 倍。贪心正交补分配之后，用带回溯的 QR retraction 对所有方向联合精炼，再清理低收益方向。多分支结果是近似解。H>192 默认使用原生网格上的 64 维 DCT 字典，同一候选另有全空间比较。稀疏支持或 OOD 使用全局空间。forecast forward 执行薄矩阵投影，不访问真实残差。

~~~python
from plugin import Plugin, explain_prediction, evaluate_explanation
p = Plugin.load("reports/ETTh1_OLinear_96/seed_2027/plugin.pt")
out = p(x, base_pred, target_indices=p.indices)
online = explain_prediction(out, p)
matured = evaluate_explanation(out, y_future)
~~~

p.load 后为 eval 模式。输出中的 components、coefficients、prediction 与部署开关一致，raw_* 另存未关闭路径。fallback_reason 编码为 0 正常、1 距离超限、2 支持不足、3 零秩。state_id=0 表示采用全局几何。explain_prediction 描述已执行的预测，evaluate_explanation 在标签成熟后给出真实残差的投影、补空间与分支平方误差贡献。该归因只适用于固定输出、完整时间窗口的平方度量。

每个 seed 的 results.csv/json 保留所有对照及 raw/gated，geometry_diagnostics.json 含支持、谱、阈值、求解目标与换基不变描述。origin_raw_gains.npy 逐行保存 origin、实际使用的 state_id 及三个分支收益。explanation_diagnostics.json 和 figures 记录测试归因、状态距离、扰动、组内旋转及案例。案例按全通道逐样本原始收益的最小、下中位、最大选定，绘制第一个目标通道，排序规则不依赖展示效果。stability.json 按标准化原型最近的整体匹配比较跨种子的 projector。
