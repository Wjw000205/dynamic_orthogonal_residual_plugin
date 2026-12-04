# ComponentSpec v06.1 与数学契约

V 是合法输入视图数；当前 V=3。J 是局部路由状态数，另有全局回退 frame 0。R_max 是时间方向预算，K_max 是输出槽位数，两者独立配置。每状态的有效秩列表、每列唯一的 owner 以及联合基 U 一起序列化。令 r_ik 为有效列归属 k 的数量，则 K_i=Σ1[r_ik>0]≤Σr_ik=R_i≤min(R_max,D,H)。空状态的 K_i 与 R_i 都为零。65 槽 fixture 使用第 64 号槽（从零计），无需位掩码编码。

源制品为对应 seed 已选择的 v05 DCT SPACE。每状态按原 head 编号、再按有效列索引拼接 U。保留每列来源和 union 内容 hash，旧分支归属只用于追溯。每个状态拥有独立的 r×r 参数 A。S=A−Aᵀ 为斜对称，I−S 可逆；O=solve(I−S,I+S) 满足 OᵀO=I。只旋转有效列，之后填充。互斥分组完全覆盖这些列，ΣP_k=UUᵀ。由此改变方向组合及其归属，同时保留联合跨度。旋转无法补回 U 之外的残差。

## 信息与表示

forward 使用 X、冻结预测 B、目标及实体顺序。历史视图和 query 沿用 plugin.py；目标时间轴上共享编码得到 Z[N,H,C,64]。每个组件以 Q_k(Q_kᵀZ)、diag(P_k)、r_k/H、预测时点位置构造 67 维输入。共享两层 Conv1d (kernel=3, padding=1，每层 GELU)，时间均值和 sqrt(mean(z²)+1e−8) 经 128→64 得到 e。将 e 与各目标的 96 维历史拼接，160→64→64 读出 w。最后的仿射层零初始化。M_k=Z w_k，a_k=Q_kᵀ M_k，δ_k=Q_k a_k。所有组件使用同一套网络权重；组件没有身份 embedding。即便无部件 ID，不同的 P 也可产生不同预测。表示能力受 rank(Q_kᵀZ) 限制。

内部只计算在至少一个状态中被占用的槽；全局未占用槽以零填充，实际空间总由 mask 判定。full-aux 保留投影前 candidate_predictions、raw 系数和分量。basis_mask、component_mask、component_ranks 对应实际 gate；raw_basis_mask 和 raw_component_ranks 对应原始 frame。系数的末端坐标沿稳定联合列索引，一条方向只在一个槽为真。raw_K/executed_K 是结构非空数，能量非零数另行统计。gate OFF 的实际分量和 rank 为零，raw 仍可非零。每个时间方向均可作用于多个目标通道。

## 恒等式与边界

将 Q_k 替换为 Q_k V，V 正交，则 P_k、描述、M_k 不变，系数变为 Vᵀa_k，重构相同。置换组件只改变输出顺序，列与 owner 同步置换也保留预测。K=1 时，联合空间内旋转属于这一换基情形。固定同一份联合系数后重新分组，其总输出恒定。跨组件旋转却会改变各 P_k，从而可改变 M_k 与预测；非零读出的构造例和梯度检验见 structural_checks.json。

令 R=Y−B。R−Σδ_k=(I−UUᵀ)R+ΣQ_k Q_kᵀ(R−M_k)。右侧正交，所以 raw MSE=联合遗漏+Σ||Q_kᵀ(M_k−R)||²/(NHC)。遗漏对可学习的共享参数及旋转为常量；两种风险的这些参数梯度一致。训练时保留 Q_kᵀR 对 Q 的梯度。该结论要求各列全部归属、联合跨度固定。若允许删列或学习联合空间，须用完整风险。候选依赖投影，旧固定候选的收益矩不再求解本目标。

I_k=(2〈R,δ_k〉−||δ_k||²)/(HC) 有正负号，固定其他输出和 gate 的删除差等于 I_k。对 OFF 使用实际零输出。这些是平方度量下的代数性质，不提供未来风险、因果机制或最优空间发现的保证。

## 部署

ComponentPlugin.from_legacy 构造新版本。ComponentPlugin.load 和 Plugin.load 都识别已选择的新制品，旧 v03/v04/v05 加载、指纹和三候选工具保留原语义。旧训练、求解和报表中 local/long/cross 的三元循环仍属于原方法；v06 owner、Cayley bank、损失及评分按有效列和 ComponentSpec 工作。卷积宽度、视图数及 fallback 码保持各自含义。新依赖 ID 绑定完整状态、schema、spec、frame policy、encoder、共享读出、旋转、owner、源身份和路由。prepare_inference 复用独立复制和冻结契约，验证后只执行共有预测核心。更换 owner/参数须重选 gate 并准备新快照。

形式上，xᵀ(I−S)x=||x||² 说明 I−S 可逆。(I−S)ᵀ=I+S，且 I±S 作为 S 的多项式可交换，代入 OᵀO 得 I。U 列正交，故 Q 的联合列也正交。归属集互斥意味着 Q_lᵀQ_k=0（l≠k），因此 P_kδ_k=δ_k、P_lδ_k=0 及〈δ_l,δ_k〉=0。对相同联合系数向量 a 的分块使用互斥掩码 D_k，ΣQ D_k a=Q a；这个零训练控制与重新计算依赖 P_k 的读出 w_k 是两种不同运算。
