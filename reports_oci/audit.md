# 代码审计与实验起点

2026-12-04 在本地 `research/fixed-union-coefficient-readout` 开始。修改前 `git rev-parse HEAD` 与 `git ls-remote https://github.com/Wjw000205/dynamic_orthogonal_residual_plugin.git HEAD` 均为 `eba6fd6fa506101ea27598dd4ecb117d7ee540b0`。相对指定提交的已提交 diff 为空。起始工作区有三项变化，已保留原貌。

~~~text
 M reports_residual_sign/README.md
?? diagnose_residual_direction.py
?? reports_residual_direction/
~~~

阅读了根目录 README、归档 independence / CAP1 / 残差诊断协议和结果，未发现适用的仓库内 AGENTS.md。按用户提供的 Windows shell 约定执行。方向诊断脚本及报告可在本地读取，未进入上述远端提交。没有收到单独附件。[旧研究入口](../README.md) · [归档准入清单](../reports_independence/admitted.json)

## 实际调用链

| 环节 | 当前代码与制品 |
|---|---|
| 合成数据 | `factorial_v02.generate(4, seed, "core")` 生成独立窗口。L=96、H=16、四个输入通道、目标 0，B 整窗为 −1 或 +1。条件均值依赖历史的四个线性统计量和可从 B 读出的分支。观测噪声标准差 0.15。 |
| 归档编码 | `ComponentPlugin.encode` 在 no_grad 中调用 `Candidates.encode_views`。因果卷积局部特征、历史分箱统计、含通道身份的跨通道统计各 32 维。ctx96 与每个未来位置的四维 query 连接。父预测头未复制，编码器始终冻结并处于 eval。 |
| 几何 | `Plugin.route` 使用从 X、B 计算并标准化的 20 维上下文，最近原型决定候选状态。超阈值或支持数不足退回 0。每个归档 seed 有独立的路由和 union；相同 seed 的所有新臂用同一份导出的纯几何 bank。校验了 fit/select 路由逐样本相等、有效列的 Gram，以及评分时历史模型在新测试集的状态。 |
| 分组 | `ComponentPlugin.from_legacy` 按有效原列顺序装入 union，再由 owner 指定各槽。固定 corrected CAP1 为单个秩 8 组件，corrected CAP6 为 2+2+1+1+1+1，其余旧容器槽为空。CAP1/CAP6 用相同联合空间。v0.5 保留其原始专家归属，在统一联合基上重算总系数误差。 |
| 系数读出 | `ConditionalReadout` 将 ctx/query 变换为 Z64。组件卷积读取投影特征、杠杆值、秩与位置，汇聚后生成合成权重。在 corrected 版本中 D=[I_H,Z_tail]，a_k=Q_kᵀDw_k，最后按组件重建并加回 B；要求 H≤64。shared 跨槽共享读出，private 每个活跃槽一份，wide 扩大同一共享网络。固定臂的 Cayley 旋转始终为零。 |
| 训练与选择 | `fit_independence.py` 复核几何、训练数据、固定编码缓存与初值后调用 `train_v06.train`；CAP1 入口为 `fit_cap1_control.py`。原 `verify_v06.coeff_loss` 除以观测残差元素数 NHC。归档 fitted heads 用 100 轮、每批 64、2400 步，按 select raw MSE 选 epoch，并在 select 上决定整模型 gate。历史 v0.5 还有其上游预训练和适配成本。 |
| 评分与制品 | `score_independence.py` 从选中权重回放，区分 raw 与 gated；`reports_independence/admitted.json` 记录三组共 15 个 SHA、选择身份和路径。本次复用全部 15 个。历史训练、报告、manifest、checkpoint 均沿用原路径。 |
| 新路径 | `oci_net.OCINet` 从 X、B 独立编码并取代旧系数预测路径。新接口接收 Geometry；合成部署另加载 `FrozenBank`，只含路由统计、联合基、owner 及元数据。加载新预测权重检查 `oci-v1`，归档共享模型仅作为复现和导出几何的来源。 |

## 旧开发集复算

重新执行三份 CAP1 checkpoint 的前向，在原先已经看过的 768 个 origin 上从实际组件投影。每项误差均除以 HC。逐 seed 的总系数误差另外与已提交符号、幅值记录相加的结果核对。得系数 MSE 0.00906393123、长度项 0.00257957036、夹角项 0.00648436087、平均余弦 0.98035279、非负先知缩放残差 0.00660284437、最大 1% origin 贡献 9.82467%。方向项 71.54% 是误差能量的份额。以旧预测为锚点的线性分解为径向 0.00246108686、切向 0.00660284437。旧观测 MSE 为 0.03145521900。用户给出的这些数值与本地复算一致。旧最终风险差距减半的参照只作历史背景，新集使用自己的基线与先知。[复算回执](development_replay.json) · [工作区方向诊断](../reports_residual_direction/README.md)

