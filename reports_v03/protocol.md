# v0.3 锁定协议 · 2026-12-04

参考 09faee7f9179f5fd1664620aa092911b0761acaf。ETTh1 H96，DLinear/PatchTST/OLinear，各一个原生 checkpoint，插件种子 2027/28/29。旧 test 仅作 observed development。P_fit 训练、S_select 早停与总体开关、G 发现沿用 v0.2，不重训基模。新结果写 reports_v03。历史表和估计先按文件身份复核。

**P0** 外层完整目标约束；内部按 (origin-stage.start)//96 全覆盖，尾块保留真实大小。逐 origin 平均；整块联合重抽 200 次，按抽到的实际窗口数归一化，重估支持、收缩、局部回退及 tau；至少 8 块。前向评分按同样的 origin 块，之前标签已成熟才训练；统计所有折，少于64个训练窗口单列阻塞。确认风险默认逐 origin，可显式选等块；最少8个不同块、严格正增量、平局保父。必须提交上游标签使用记录及已观察区间。候选/路由/frame/发现数据绑定，新 frame 待选择，关 gate；S_select 平均 MSE 严格下降才开启。历史权重只在显式 replay 中继承旧布尔值。FP32 forward 对 FP64 记录用 MSE/MAE 绝对 5e-6，输出绝对 3e-5、相对 2e-5；状态、mask、origin、gate 完全匹配，不能给不同路由放宽容差。三基模各一次原生测试遍历；所有72旧部署全窗对照。独立路径，原生测试 batch、4热身+12同步计时、逐条清理及 reset GPU 峰值。

**P1-A** 只重现缺权重的 identity/core/rank4 三个原预算训练，记录参数 hash 和旧表差。A/B 先复用估计器，C_struct 固定真实方向与分工，C_matched 每个真方向仅在 G 选收益最大的 head，D 理想候选。mu 与潜状态 oracle 分列；rank0/1、hidden/noise_only 是冻结候选/理想参照回归，不新增网络训练。

**P1-B** 三个 seed、每 seed 仅三次小头训练。两个状态各 4 个正交方向；固定4选对称的 (u_a+u_{a+4})/sqrt(2)，固定8用真实联合基，动态用状态内4列。固定4是预先指定的总体平局方向。全部可用相同合法历史四个观测摘要和同一个可见状态符号；共享结构的 encoder 与逐方向共享标量头接受真实时间列作方向查询。各组相同初始权重、完整残差 MSE、1536/512 训练与早停、100轮上限/耐心10、同一优化器，另报每样本激活秩、联合秩、方向字节、参数、延时与乘加数。

**P1-C** 若 C_matched 和各单头真实联合空间仍在三 seed 均明显高于 D 的噪声水平，检验唯一候选变化。冻结对应 identity encoder，按同一独立命名种子初始化旧标量头和完整 DCT16 头，均使用相同历史表示与逐步 query。新头对逐步隐藏表示池化后产生系数，记录参数与聚合差异。相同100轮/耐心10；若双方均触顶且二者最后10轮的最佳验证点都在最后5轮，则该 seed 成对延长至400轮上限（同样早停），不看测试追加。DCT 在三 seed 均降低相同预算下三头平均无噪声预测误差才启动真实扩展；真实端固定 v0.2 identity encoders，H96 字典上限64，沿用真实20轮/耐心5。该扩展属于候选家族比较。不开独立身份消融，不研究累加父模型。

**P1-D** 理想候选受学习路由限制时，在同一冻结的 KMeans 路由、估计 frame、候选上比较原动作、最佳常量、按原型动作表、线性条件收益 ridge（标准化 context，惩罚 1e-3，截距不惩罚）。独立 R_fit/R_stop/G_confirm/final 合成样本 1536/512/512/768，分别用原种子加 10000/20000/30000/40000，新生成器调用之间独立。允许 zero、global、所有达到支持且当前非 OOD 的完整局部 frame；不可用的拟议动作回到 global。平局 zero、global、编号升序。各策略在 R_stop 相对 global 严格有益才保留，在 G_confirm 对 zero 严格有益才部署。末段仅评估合法条件均值收益、同资格条件 regret、含噪风险和动作频率。真实 R_fit/R_stop/G_confirm 缺失则阻塞。

**P2** 各 seed 主组共用 v0.2 legacy 候选，history96 frame；global_single_cross、routed_single_cross、global_multi、dynamic_multi，同一 rank_cap=8、原算子和 tau。另报 base、signed ridge、contextual ridge、Direct、shuffled、旧 legacy anchor。每方法自己选 gate。记录同 origin 的损失差、逐块变化、零头与活跃头分别计数。判据为效应大小、配对方向与强对照，旧开发时间区间不是新确认集。P0 若有未解边界/数值问题，只阻塞依赖分支。

追加 2026-12-04 06:06（主分析已完成）：补记前向第二折仅有一个成熟训练窗口时的全局估计，供核对所有数值上可评分的 origin。单独标记描述性超低训练支持。预注册的主要留出汇总仍按每折训练至少64窗计算；块长、局部支持量、bootstrap 及确认门槛均不变。合成重训候选记录新旧权重 hash 是否逐位相同，并使用原定数值容差比较原系统 MSE。
