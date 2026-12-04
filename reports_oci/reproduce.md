# 训练、推理与复核

从仓库根目录运行。此次环境为 Windows、PyTorch 2.5.1+cu121、RTX 4070 Ti SUPER，在 CMD 中先设置解释器。使用其他已安装依赖的环境时替换 PY。

~~~bat
set "PY=%USERPROFILE%\.conda\envs\my_fram\python.exe"
"%PY%" test_oci.py
"%PY%" -m pytest -q test_component_v06.py test_coordinate_readout.py test_independence.py
"%PY%" oci_study.py --smoke
"%PY%" oci_study.py --smoke --arms joint
~~~

smoke 使用单独目录，A/B 各一轮。正式独立训练可按下列入口执行。默认使用全部五个初始化，独立模型由同一初始化的 A 权重开始 B。已有匹配回执时训练器校验身份后复用；保留原有目录即可评分。要从空输出复训，可在包含原归档 checkpoint 的另一份工作区复制新源码及 reports_oci/protocol.json 运行。入选权重与 trace 分别为 selected.pt 与 training.json。

~~~bat
"%PY%" oci_study.py --arms initial
"%PY%" oci_study.py --arms full local
"%PY%" oci_study.py --arms mlp aligned_mlp ridge
"%PY%" oci_study.py --seeds 2027 2028 2029 --arms no_birth plain frozen_mlp single
"%PY%" score_oci.py
"%PY%" diagnose_oci_channels.py
"%PY%" check_oci_native.py
"%PY%" draw_oci.py
"%PY%" report_oci.py
~~~

首轮组别比较锁定前，先根据三份 select 的 full 与 initial 决定是否纳入第二批消融。上述已执行的消融满足该条件。可选的 C 阶段单独保存，正式比较没有使用 C 结果。

~~~bat
"%PY%" oci_study.py --seeds 2027 --arms joint
~~~

## 推理

无参数演示读取已有 2027 full 和对应冻结几何，输出四条样本的预测形状。输入文件格式为 torch.save 保存的字典，键 x、b，形状分别为 [N,L,4] 与 [N,H,1]（该归档配置为 L=96、H=16）。X、B 的通道顺序和尺度须与训练时一致。新模型只依赖自身权重与合法几何。

~~~bat
"%PY%" infer_oci.py
"%PY%" infer_oci.py --run reports_oci/runs/2027/full --inputs batch.pt --out prediction.pt
~~~

直接传入外部的、可逐样本变化的联合基时，用下面的 API。owner 是 [N,R_padded] 的 long 张量，−1 表示 padding，非负数是对应列的组件。slots 为槽容量，可大于实际非空 K。validate 用于几何进入系统时检验有效正交列。版本化模型的参数形状由输入通道 schema、patch 长度与隐藏维决定。已训练权重对新的预测长度或任务的预测质量需要另行检验。

~~~python
import torch
from oci_net import Geometry, OCINet

net = OCINet.load("reports_oci/runs/2027/full/selected.pt")
geom = Geometry(U, owner, slots, state).validate()
with torch.inference_mode():
    prediction = net(X, B, geom)
    details = net(X, B, geom, diagnostics=True)
~~~

## 复核文件

后续机制诊断的两批新确认样本、同预算实验、专用模型加载入口及命令见[诊断报告](diagnosis/README.md)。

- protocol.json 固定训练和测试 seed、数据、阈值、预算与组别。admitted.json 是评分前已核对的 57 条身份。
- bank-*.pt 只含路由统计、U、owner 和元数据。每项训练回执含 bank 哈希、fit/select 数组哈希、模型与训练器源码哈希、设备、曲线、选择 epoch、开启状态及 checkpoint 哈希。主评分数据和信号的 SHA 在 score_receipt.json。
- origin_metrics.csv.gz 记录每一行的 seed、arm、origin、state 与误差分解，by_seed.csv、primary.csv、paired.csv、tails.csv 可由这些行汇总。components.csv 给出逐 seed 的能量、有标签后验收益与负收益频率。single 用其实际单组，其余新臂用固定 CAP6 owner。
- 历史输入检查点清单见 ../reports_independence/admitted.json。复算旧方向结果的输出是 development_replay.json。没有单独附件依赖。
- smoke_preflight 保留首轮实现预检生成的制品，只作流程记录，未进入正式比较。structural-tests.txt、legacy-tests.txt 和报告记录了验证结果、修复过的检查及运行范围。

