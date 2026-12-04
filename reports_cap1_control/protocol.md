# corrected_cap1_control 预注册协议

基线与训练器版本 8235a7842df59bf7732713b3c3a2191047e1df09。训练前检索已有 protocol 和 manifest，319872019 无匹配。协议字节的 SHA-256 由 resolved_configs.json 记录并绑定到每份训练制品。新入口源码另行记录文件 SHA。

只训练 2027、2028、2029 各一个 cap1_fixed。从对应 v05 DCT SPACE 出发，frozen 三视图、context 96、query 4、H16、R8、八槽、单一活跃槽含全部八列（含全局状态）。统一 coordinate-v1 读出 [I16,Z_tail48]，58,624 个共享参数。对照 cap6_fixed 继承相同有序联合基，分组 [2,2,1,1,1,1]。以 seed+6000 初始化并比对 predictor 全状态哈希。旋转固定为零。无需搜索几何。

generate(4,seed,"core")。原 fit 1536 梯度训练，geom 768 已提供联合空间，select 512 选择 epoch 和 gate，test 768 作为已观察 development。复用 train_v06.train，fresh AdamW lr .001、weight decay .0001、betas (.9,.999)、eps 1e-8，batch 64，100 轮，无提前终止。CPU seed+6100 批序逐字节核验。每步按 N×H×C 归一的无门控空间损失。完整 select raw MSE 评估 epoch 0..100，严格改善，平局保留较早者。原子导出最佳 bundle 和 trace 后按既有严格正增益规则重选 gate。

固定纳入每 seed 的 cap1_fixed（本目录 runs/{seed}/cap1_fixed/selected.pt）、cap6_fixed、cap6_rotated（reports_coefficient_fix/runs/{seed}/{fixed,rotated}/selected.pt）和 v05_space（reports_v05/runs/{seed}/dct/SPACE_MATCHED.pt）。三份必需配对全部通过 SHA、选择和来源核验后才开放留出。不可恢复的辅助缺失须提前记 BLOCKED_REFERENCE，仅列可用配对并标记 INCOMPLETE_REFERENCE，主制品缺失禁止开放。先回放已观察 development 和 fresh119872019，验证归档均值差 ≤5e-6。FP32 atol=3e-5、rtol=2e-5。秩阈值 64×eps32×最大奇异值，去除 padding。

FRESH_CAP1=319872019。仅最终评分调用 generate(4,319872019,"core")[0]["test"]，所有制品共享 768 个 origin。主要指标为部署 gated MSE，主差 Delta_group=cap1_fixed−cap6_fixed，正数表示固定六组件改善。次差 Delta_rotation=cap6_fixed−cap6_rotated、Delta_combined=cap1_fixed−cap6_rotated。实际参考差为各模型减 v05_space。逐 seed 报 raw/gated MSE、MAE，再三对等权平均。新样本的标准误为每 origin 三对差均值在 768 个 origin 间的样本标准差除以 sqrt(768)。均值 ±1.96 SE 为固定制品下的条件性正态近似区间。各比较共享样本，不估计训练随机性或集成风险。已观察回放只作描述。oracle μ 仅最终诊断。保留负结果、OFF 和边界 epoch，停止于预定预算。只评价同生成器。推理用首个 development 批，缓存 B、prepared prediction-only，4 次预热、12 次同步计时取中位数，记录 batch 大小。

