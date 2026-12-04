# 复现、分支定义与结果口径

在仓库根目录运行，原环境为 Windows、my_fram、PyTorch/CUDA。本研究使用公开 MPI Jena 屋顶气象站的新时间线，原归档 DLinear、归档 scaler、2020 年冻结几何和各 seed 的初始头作为只读上游输入。[来源、许可与处理](data/README.md) · [预登记协议](protocol.json)

从全新检出可直接查看逐窗口预测误差、评分表和训练回执，并用发布的插件权重、几何银行以及已标准化的 X、B 运行插件推理。逐值重建基模预测和从头复训还需初始化 `vendor/DLinear` 子模块，并恢复原 2020 Weather CSV 及本机 `reports/weather_DLinear_96/` 的匹配 checkpoint、原生配置和缓存；这些上游文件未随本轮提交。对应身份见 [timeline.json](timeline.json) 和[来源回执](data/source_receipt.json)。

~~~bat
python prepare_weather_extension.py
python -m pytest -q test_weather_split_model.py test_weather_split_stats.py
python train_weather_split.py
python score_weather_split.py
python analyze_weather_split.py
python report_weather_split.py
~~~

制备脚本校验固定的 ZIP 数据哈希、历史重叠的全部记录和归档 FP32 标准化序列。复核原基模时从固定 vendor commit 的 DLinear 源码实例化归档配置，严格加载原权重，在 64 个旧窗口用相同批大小与原始导出值对照。新时段的 B 只读截至 origin 前的 336 步历史。H=96；时钟沿用站点记录的十分钟刻度。剔除任意历史或未来步缺测、无效或不连续的窗口；时间边界上的评估只留未来 96 步均在本月的 origin。[基模与数据身份](timeline.json)

每个月的四个分支、三个 seed 共用该折同一训练和选择区间，每个分支重新初始化。2027 使用原选中 A，2028、2029 使用上轮训练的初始头；三份 A 均只使用过 2020 年资料。编码器和初始头全程固定，缓存相同 Z 以减少重复开销。仅径向与仅切向均保留两层有界向量消息和生成，分支名称指实际输出到联合系数空间的改变量。仅径向计算最终描述再输出有符号的 r·u₀，近零锚点时返回零；仅切向输出 v−u₀〈u₀,v〉，近零锚点按已有模型约定使用 v。联合分支沿用原稳定模型的运算，在相同初始值与批序下对输出及 AdamW 更新做逐位回归验证。普通 MLP 读取同一冻结特征的完整时间展平及路由 one-hot，隐藏宽度 5；四臂的训练样本数、批序、更新数与 epoch 候选一致。[分支源码](../weather_split_model.py)

每折训练只用预测月之前的前 21 天子段；紧接着的 7 天选 epoch。两个子段合计 28 天，标签不越界。最靠近原始分界的历史输入可以来自此前时段。2、3、4、5、6 月依次向前，较早评价月的部分标签到后续折训练时已经可观测。四种模型都记录 6 轮后的权重和由选择集从 epoch 0–6 选出的权重。评估中不套用旧的四段部署门控，直接检验所学修正在新窗口的效果。每月目录下的 windows.json 保存训练和选择 origin，文件内的 origin 是 Unix 起点计的十分钟时钟格；训练回执、两个 checkpoint 的身份和曲线在对应月份/种子/臂子目录。

评分前锁定全部制品，加载及逐项检查来源。selected 表为主分析，last 表为始终执行第 6 轮权重的事先规定的对照，用于区分选回零更新与实际训练出的方向。两套评估在同一批共同 origin 上运行，不能算两次独立验证。持续改善定义为同一 seed 在五个不同月份都取得正平均增益；另列出各自的正收益月份数。逐 seed 表汇总时按有效 origin 加权。期间的平均 MSE 增益等于参照误差减当前模型误差。相对冻结初始头的增益可进一步分解：设锚点还需系数修正 e，网络实际改变量为 d，则增益为 (2〈e,d〉−‖d‖²)/(HC)；径向与切向的两项相加等于该增益。MLP 的分解仅是已输出向量在共同锚点上的事后投影。[统计实现](../weather_split_stats.py)

部署任一已选分支时使用实际月份和种子对应的制品及该实验绑定的银行。已有 X、B 需沿用归档原生标准化尺度，并提供实际的通道 ID。MLP 使用 oci_runtime 的加载器。

~~~python
from weather_split_model import load_predictor
p = load_predictor("reports_weather_split/2021-06/2027/tangent/selected.pt",
                   "reports_oci_v2/banks/weather_DLinear_96.pt", "cpu")
prediction = p.predict(X, B, channel_ids, target_ids)
~~~
