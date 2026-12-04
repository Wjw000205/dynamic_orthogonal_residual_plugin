# 复现

使用仓库根目录和 v06 的 PyTorch/CUDA 环境。完整训练、选择和评分分开执行：

~~~powershell
$py = 'C:/Users/33932/.conda/envs/my_fram/python.exe'
& $py -m unittest -v test_coordinate_readout test_component_v06 test_v04
& $py fit_coefficient_readout.py
& $py score_coefficient_readout.py
& $py report_coefficient_readout.py
~~~

已有六套 selected.pt 时可跳过训练脚本。每臂的 best.pt 在选 gate 前原子保存，含最佳 epoch 的全部权重、旋转、归属和 101 次验证记录。selection.json、lineage.json 和 manifest.json 可核对源/新制品、数据与执行代码。origin_metrics.csv.gz 含每个模型的成对逐样本分数。回归测试同时覆盖历史组件版本。

API：用 ComponentPlugin.from_legacy(parent, 6, version=COORDINATE_READOUT) 创建显式新版本。既有 ComponentPlugin.from_legacy 的默认版本保持 v06。使用 Plugin.load(path).eval() 加载新旧已选择制品，prepare_inference() 仍执行完整绑定检查。

本次冻结父 U、路由、支持、owner 与编码器，只改变输出时间特征矩阵。给定任一有效组件的列正交基 Q，新的投影读出矩阵为 [Qᵀ, Qᵀ Z_tail]。它与自身转置的乘积为 I+Qᵀ Z_tail Z_tailᵀ Q，因此秩至少为组件秩且最小非零奇异值至少为 1（FP32 有舍入）。这是对可用线性坐标的保证；网络仍需从合法输入学会预测权重。原 64 维 Z 继续完整参与组件描述，共享网络的全部参数保持实际参与。本实现显式限定完整坐标版本 H≤64，原有长 H 模型沿用旧读出。
