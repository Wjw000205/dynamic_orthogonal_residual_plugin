# 2021 年下半年 Weather 新观测

原始观测来自德国耶拿 Max Planck Institute for Biogeochemistry 的 WS Beutenberg 屋顶气象站，以 CC BY 4.0 发布。新增源压缩档保存在本目录的 source 中，2021 年上半年源档复用上次实验文件。[数据目录](https://www.bgc-jena.mpg.de/wetter/weather_data.html) · [2021b 官方 ZIP](https://www.bgc-jena.mpg.de/wetter/data/mpi_roof_2021b.zip) · [许可](https://creativecommons.org/licenses/by/4.0/)

运行 `python prepare_adaptive_weather.py` 可由两个半年度文件重新制备本目录数组。2021a 全部 26,064 行的时间戳、有效掩码和标准化值（含缺测位置）与已归档的上次 Weather 数组逐项相同。上一轮已验证官方站点 2020 年下半年的 26,496 行与原基准时间戳及数值全部匹配。本次检查两个半年度的 21 个官方字段名称和顺序完全一致，继续将 CO₂ 对应为 OT，沿用归档中的单位字符映射和原基模训练时的均值、标准差。[上次数据验证](../../reports_weather_split/data/README.md) · [制备代码](../../prepare_adaptive_weather.py) · [来源与 SHA-256](source_receipt.json)

合并时间轴从 2021-01-01 00:10 至 2022-01-01 00:00，共 52,560 行，每 10 分钟一行，连续且唯一。新增 2021b 从 7 月 1 日 00:10 开始，共 26,496 行，其中 max. PAR 在 7 月 5 日 11:40、13:40 和 7 月 7 日 13:00、13:10 有四处 −9999。遇到任一列无效，整行记为缺测并保留原站点时刻。2021a 另有 8 行缺测。series.npy 按原尺度转为 float32，缺测行全为 NaN；timestamps.npy 为 datetime64[ns]，valid.npy 为行级布尔掩码。历史或未来包含缺测的窗口排除在评价之外。

按 L=336、H=96，预测标签必须完整落在当月，允许输入历史跨月，2021 年 7 至 12 月可用预测起点数依次为 3,370、4,369、4,225、4,369、4,225、4,369。首个有效的 7 月预测起点为 7 月 2 日 21:00，已进入新增观测时段。
