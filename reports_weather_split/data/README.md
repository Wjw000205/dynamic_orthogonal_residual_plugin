# Weather 后续观测来源与对齐

使用德国耶拿 Max Planck Institute for Biogeochemistry 的 WS Beutenberg 屋顶气象站公开 ZIP。原始观测按 CC BY 4.0 许可发布。本目录保留 BGC 提供的 2020 年下半年和 2021 年上半年压缩档及 SHA-256。派生处理包括字段别名转换、使用原归档训练 scaler 标准化、标记缺测和 FP32 序列化。[数据下载目录](https://www.bgc-jena.mpg.de/wetter/weather_data.html) · [气象站说明](https://www.bgc-jena.mpg.de/en/servicegroups/fieldexperiements/locations/beutenberg) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

2020 年 7 月 1 日 00:10 至 2021 年 1 月 1 日 00:00 共 26,496 条站点记录与原 Weather 文件逐行核对。全部时间戳和全部 21 列原值一致。最后一列 `CO2 (ppm)` 对应原基准的 `OT`；三个含 µ、² 的单位名恢复为冻结基模记录的列名。原归档训练 scaler 变换后与冻结缓存中的同期 FP32 张量逐位一致。

后续从站点记录时间 2021 年 1 月 1 日 00:10 至 7 月 1 日 00:00，共 26,064 行，连续间隔 10 分钟。仅 `max. PAR` 发现原始 -9999 标记，5 月 5 行、6 月 3 行。保留规则时间轴，对有无效值的整行写入 NaN，valid.npy 标为 False。每条训练或评价样本的完整历史和完整未来都须通过 valid 检查。数据未插值，未拟合 2021 年的 scaler。

| 文件 | 内容 |
|---|---|
| series.npy | 仅含新时间线，原通道顺序与尺度，float32，形状 (26064, 21) |
| timestamps.npy | 同一行索引对应的原站点记录时间，datetime64[ns] |
| valid.npy | 按所有通道合并的行有效标记，bool |
| source_receipt.json | 原始来源、授权、schema、SHA、全部异常时刻、转换与验证结果 |

在仓库根目录运行 `python prepare_weather_extension.py` 可核验原始文件并重建派生数组。在空的 source 目录中执行时会从官方源下载并检查固定哈希。[制备脚本](../../prepare_weather_extension.py) · [来源回执](source_receipt.json)
