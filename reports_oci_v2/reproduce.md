# 复现与正式推理

在仓库根目录使用本机 my_fram 环境。下列 CMD 命令依次复核迁移，训练并锁定两类制品，评分并生成诊断。首次干净复现需要已发布的 v1 归档，以及本机原始真实数据、官方 checkpoint、预测缓存和元信息。真实任务沿用原仓库的 cache/manifest.json 路径与校验和。已选权重和固定 bank 单独部署时不需要训练数据。

~~~bat
set "PY=%USERPROFILE%\.conda\envs\my_fram\python.exe"
"%PY%" migrate_oci_v2.py
"%PY%" study_oci_v2.py
"%PY%" native_oci_v2.py
"%PY%" score_oci_v2.py native
"%PY%" score_oci_v2.py synthetic
"%PY%" diagnostics_oci_v2.py
"%PY%" report_oci_v2.py
"%PY%" -m pytest -q test_oci_v2.py test_oci.py test_oci_mechanism.py
"%PY%" infer_oci.py
~~~

上述训练脚本对已有匹配回执进行身份校验后复用。全新拟合应在另一份包含相同上游制品的工作区中进行，仅复制 reports_oci_v2/protocol.json 和 weather_recovery.json 到新的输出目录。训练过程从选中 A 和共同强锚点继承权重，其他新模块重新初始化。每个确认域的锁列出所有新候选、bank 的实际 SHA；评分前校验锁。真实恢复流程直接重现已登记的较小学习率版本；原协议失败的原因和已完成上游制品保存在本轮报告中。旧 v1 继续可用 `python infer_oci.py --run reports_oci/runs/2027/full`。

## 正式 API

将项目模块放在 Python 搜索路径上，两个文件路径可以是绝对路径；当前目录可以是空目录。调用者须以 bank 指定的训练尺度提供 X、B。真实缓存已有原生 train scaler 变换，不要二次标准化。输出预测与提供的 B 目标顺序一致。

~~~python
from pathlib import Path
import torch
from oci_runtime import load_predictor

root = Path(r"F:\Python program\dynamic_orthogonal_residual_plugin\reports_oci_v2")
p = load_predictor(root/"core/2027/base_only.pt", root/"banks/core-2027.pt", device="cpu")
x = torch.zeros(4, 96, 4)
b = torch.ones(4, 16, 1)
ids = ["target", "role2", "role3", "other"]
aux = p.predict(x, b, ids, ["target"], return_aux=True)
torch.testing.assert_close(aux["prediction"], b + aux["component_predictions"].sum(1))
~~~

将模型路径替换为 core/2027/role_full.pt 可部署与历史诊断数值一致的完整版本，core/2027/cross_refine.pt 对应强锚点上的新版跨组件细化。对于真实 ETTh1/DLinear 使用 ETTh1_DLinear_96/2027/role_frozen_mlp.pt 与 banks/ETTh1_DLinear_96.pt，通道和目标 ID 均使用原 manifest 的实体名。Weather 的后续臂位于 weather_DLinear_96/2027/recovery。专用 `ModelSpec` 与状态字典共同决定网络结构；同一 H、不同银行也会被 SHA 检查拒绝。

对 seed 2027 的 32 个选择窗口，CPU 与 CUDA 分别从相同模型包加载，base_only、role_full 和 cross_refine 的 FP32 预测最大差分别为 1.43e−6、1.55e−6 和 1.43e−6。[设备回放记录](device_parity.json)

CLI 的正式 `--inputs batch.pt` 读取包含 x、b、channel_ids、target_ids 的 torch 字典。模型包内的 `provenance` 记录迁移源权重或训练 parent、bank 和协议，完整训练历史可从同目录 JSON 或 training_costs.csv 继续追溯。推理时没有对这些回执路径的依赖。

## 制品索引

- migration.csv 为三个 seed、三个制品的逐张量最大误差；historical_replay.csv 为旧确认 II 的逐 seed 重放。
- core、sparse_coupled、dense_coupled 目录下每个 seed 的 pt 与 JSON 保存实际权重及训练曲线。已迁移的 core 预热和基准 MLP 保留原诊断的曲线；training_costs.csv 给出依赖链和前置成本。
- 四个真实任务目录的 fit_origins.json、select_origins.json 是实际用于插件拟合和选择的原始时间索引。每个任务绑定自己的基模 checkpoint、train scaler 和几何。评分所用 test origin 逐项保存在 native/origins.csv.gz 中。
- synthetic 与 native 子目录分别保存逐 origin、逐 seed、配对区间、组件收益、尾部、推理时延、CUDA 内存及数据指纹；tables.md 为汇总。architecture.md 来源于最终已选制品的计算图。diagnostics 中的 PT 只保留小样本中间张量。
