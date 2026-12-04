# 自适应读出实现与复现

[结果与边界](README.md) · [固定协议](protocol.json) · [数据与基模身份](timeline.json) · [评分快照](evaluation.json)

## 前向与选择规则

[预测网络](../adaptive_experts.py)读取同一冻结角色编码器的 Z。每个目标、时刻和组使用 72 个输入，包括 32 维位置特征、32 维时间均值、该组投影矩阵对角元、秩/H、h/H 与 5 维路由 one-hot。候选为仿射、两层 GELU MLP、两层核宽 3 的时间卷积（膨胀率 1 和 2，GELU）。对称卷积只读起报时已知的特征。各头标量输出经过 tanh 后投影到相应 Q 的坐标，直接预测对 B 的完整修正。新头沿用有界输出思路，未叠加此前的两层向量消息、径向头或冻结初始预测。原有径向与切向版本仍可回放。

设组 k 的头输出时间场 f，开关为 d。执行系数为 d Qᵀ tanh(f)，时间修正为 Q 乘该系数，所有组相加后加回 B。单组单通道系数范数至多为 √H。正交性保证平方误差收益可加。组内换基时投影对角元与秩不变，系数相应旋转，时间预测保持一致。私有头绑定到组，重命名时绑定跟随。跨组旋转改变了问题。没有统计独立性保证。

[分组、选择和门控](../adaptive_policy.py)只改变列归属，保留路由、联合基、列顺序和有效总秩。原银行状态 0 的秩为 1+1，状态 1 为 1+2，状态 2 为 2+1，另两个状态为空。评价期实际出现前三个状态。候选有合并成一组、原 owner、逐列三种。R=2 时后两种可能有相同 K 和分区，但候选训练的槽数与权重不同。自适应粒度为月份和路由，目标通道共用决策，不搜索所有集合划分。

|名称|计算|
|---|---|
|union、shared、private、atomic|单组 MLP、原两组共享 MLP、原两组各自 MLP、逐列各自 MLP|
|union_linear、linear_pair、atomic_linear|各分区的独立仿射头，含最终 tanh|
|union_tcn、tcn_pair、atomic_tcn|各分区的独立时间卷积头|
|owner_same、owner_match|固定原分组，从对应三个独立头候选中选。same 要求同路由各组使用同类网络，match 可逐组选不同类型|
|adaptive_same、adaptive_match|同样规则，另选分区。与对应 owner 比较会扩大选择范围|
|后缀 _gate|对以上各项加逐路由、逐组开关|
|adaptive_match_global、adaptive_match_state_gate|同一混配结果，分别用全局一个开关或每路由一个开关|
|base、flat_mlp|冻结基模、上轮同预算 role_frozen_mlp。后者读取展平 Z 与路由，在冻结初始头上追加预测，隐藏宽度 5，额外冻结初始头 33 参数。两者不参与分区选择|

每个候选在所有训练路由上拟合。私有头按分区内槽位绑定，可以跨路由共享该槽位的参数。训练目标是观测残差的正交投影，系数 SSE 除以 NHC，padding 为零。末层从零开始，展平 MLP 的 epoch 0 仍含初始预测。冻结特征在 eval 下预计算。AdamW，学习率 0.001，权重衰减 0.0001，batch 16，6 轮，每个候选重启优化器并重放相同批序。选择 0–6 轮中观测输出 MSE 最低的权重，同分保留较早轮次。

选择周按路由估算每组平均收益 G = (2〈Y−B,δ〉−‖δ‖²)/(HC)。同类方案最大化组收益和，混配可逐组最大化，组装后无需再训练。每个候选先以整套读出共用的最佳轮次固定，未给每组额外挑 epoch。分区同分优先较少组，再按预设候选顺序。选择周未见的路由按策略回退到固定候选（自适应回退单组 MLP）。若选择和校准都未见，带门控策略关闭，未门控继续使用回退；空空间始终返回 B。

开关只读随后的一周。按站点时钟等分为四段，每段 252 个十分钟刻度，剔除预测目标跨段的窗口。至少三段平均收益为正、最后一段为正、所有保留起点合并后为正才开启。无数据段不计正。可分别关掉同一状态的不同组。K 计入所有非空组，active_K 只计允许执行的组，已开组若选中零头仍可输出零。逐起点表对 base 用 K=0、展平 MLP 用联合空间是否非空作占位。mixed 记录开关前选到多种网络。

## 运行

从仓库根目录运行。实测 Windows、PyTorch 2.5.1+cu121、RTX 4070 Ti SUPER。需要项目依赖和固定的 DLinear 子模块。下列回放读取随附的基模权重、配置、标准化时间线、旧角色编码器、银行和新权重，不依赖原机器的 Weather 缓存路径。

~~~bat
git submodule update --init vendor/DLinear
python -m pytest -q test_adaptive_experts.py test_adaptive_policy.py test_adaptive_runtime.py
python replay_adaptive.py --fold 2021-07 --seed 2027
python replay_adaptive.py
python verify_adaptive_selection.py
python check_adaptive_runtime.py
python summarize_adaptive.py
python diagnose_adaptive.py
python diagnose_k1.py
~~~

独立重训使用新的输出目录。省略月份和 seed 可以重训全部候选。该入口保留正式策略和分数，另存权重、曲线与回执并打印选择差值。跨设备或库版本可能有浮点差异，选择证据核验执行严格比较。

~~~bat
python replay_adaptive.py --refit scratch_adaptive --fold 2021-07 --seed 2027
~~~

原实验流水线另会复核旧的原生缓存、基模 manifest 中的 checkpoint 路径、子模块提交及 64 个先前窗口，因此需要原 Weather 缓存和路径。训练脚本复用身份一致的已有回执。若完整重建，请在独立工作副本中使用新的输出位置保存本次结果，避免混用旧锁。普通复核直接用上面的归档命令。

~~~bat
python prepare_adaptive_weather.py
python train_adaptive.py
python select_adaptive.py
python score_adaptive.py
python summarize_adaptive.py
python diagnose_adaptive.py
~~~

每月 windows.json 保存站点十分钟时间索引，原点为 1970-01-01。月/seed 目录中的候选 .pt 和同名 .json 分别保存选择权重、来源与每轮曲线。plans.json 记录选择、开关和各校准子段证据。[逐起点评分](origins.csv.gz)可独立汇总。[状态决策](state_decisions.csv)中 n 为后续起点数。[分量收益](group_gains.csv)中 raw_future_gain 是固定选择后若执行的后验收益，executed_gain 将已关闭项置零。[贡献表](contributions.csv)各行是除以全体记录数后的贡献，同一 axis 内加总还原全体差值。不同 axis 不能再相加。

## 推理

[独立加载器](../adaptive_runtime.py)校验版本、权重与银行哈希、通道身份和组绑定。只加载策略可能使用的候选，实际前向可以计算被选候选中的其他槽位，但只写入启用组的系数。全关批次可跳过编码器。输入 X 和 B 为原生标准化尺度的张量，分别形如 [N,336,21] 和 [N,96,21]。调用方提供各自真实列 ID；输出顺序与 B 一致。下面以 11 月已锁策略为例。

~~~python
from adaptive_runtime import load_predictor

p = load_predictor(
    "reports_adaptive/2021-11/2027",
    "reports_oci_v2/weather_DLinear_96/2027/initial.pt",
    "reports_oci_v2/banks/weather_DLinear_96.pt",
    policy="adaptive_match_gate", device="cpu",
)
out = p.predict(X, B, channel_ids, target_ids, return_aux=True)
prediction = out["prediction"]
# out["state"], out["K"], out["active_K"], out["experts"], out["enabled"]
# out["component_predictions"] contains executed corrections in [N,K_padded,H,C].
~~~

2028 和 2029 使用 reports_weather_stability/runs 下对应 seed 的 initial.pt。部署不能借用未来月份的策略。换基模、尺度或银行需要重新验证和拟合。单组 TCN 可指定 policy="union_tcn"。展平 MLP 继续通过 oci_runtime.load_predictor 加载该月的 flat_mlp.pt。

## 已执行核验

- [测试结果](tests.txt)覆盖仓库中 vendor 外的 test*.py，共 74 项及 4 个子测试通过。新增测试覆盖分组、换基、绑定、空槽、可变秩、跨段剔除、门控、通道重排与错误制品拒绝。
- [实际部署回放](runtime_check.json)使用全部 18 份月与 seed 组合，各取 16 个历史选择输入，检查 30 个策略。FP32，绝对和相对容差均为 2e−6。系数、预测及通道重排差为零，组件重建最大差 4.77e−7，全关精确回到 B。
- [评分](evaluation.json)用 FP32 前向生成系数、FP64 重建并计分。逐起点观测 MSE 改善与各列收益和的最大差为 4.22e−7。统计独立或因果贡献不能由该恒等式推出。
- [独立回放](verified_replay.txt)复算 2,392,992 行，MSE/MAE 与 CSV 最大差 7.11e−15。[历史决策回放](selection_check.txt)复算 540 个策略及校准证据。[额外重训抽查](refit_check.txt)覆盖 7 月 2027 的 11 个候选，轮次及选择误差一致。
