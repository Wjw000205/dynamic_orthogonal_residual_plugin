# 固定七组使用相同在线更新的补充对照

这些对照在主实验方案锁定后追加，用于分析分组和在线更新的作用。每个任务、时段、seed 均复用已训练专家、月前校准矩阵和相同评分起点。总时间秩 96。固定组按 DCT 列 0、1、2、3–7、8–15、16–31、32–95 划分。两边低频都在完整 96 步标签到达后更新，岭回归和神经网络使用相同的分类型先验规则，高频保持各自的段初强度。

|补充方案|动态参照|分组之后的处理|
|---|---|---|
|online_fixed|online|对已有 cal_fixed 直接增加在线反馈。月初衰减沿用固定组专属系数|
|online_fixed_matched|online|使用与动态混合方案完全相同的月初校准系数和候选池|
|online_fixed_ridge|online_ridge|使用相同的限岭校准系数。两边在最终选型时均限于关闭或四个岭回归器|

后两项分别从同一批历史矩阵构造匹配和强度统计，先在固定组内重选专家，再按对应动态参照的冻结系数衰减。程序逐组检查复算的混合匹配与已有固定策略一致。每个起点重新执行两个动态参照，核验与原归档的 MSE、MAE 相符。

动态方案允许低频旋转与组合，也允许同一高频带内拆分为多组。改变分组还会改变选型和每组可用于更新的信息。因此对照检验整套分解和匹配的实际效果。低、高频收益差按正交性精确相加，可以定位差异来自哪个频带。三个在线固定对照扩展了原决策集合。这里直接比较误差，主实验的联合上界只对其原集合提供保证。

## 配对结果

表中差值均以固定组改善为正。胜 seed 基于全期起点均值，分母为 3。胜时段基于三个 seed 平均，ETTh1 共 4 段，Weather 共 12 个月。

|任务|固定方案|固定 MSE|动态 MSE|固定改善|低频差|高频差|胜 seed|胜时段|
|---|---|---:|---:|---:|---:|---:|---:|---:|
|[ETTh1 DLinear](fixed/ETTh1_DLinear_96/by_seed.csv)|online_fixed|0.5112986|0.5079435|−0.0033551|−0.0018711|−0.0014840|0|1|
|ETTh1 DLinear|online_fixed_matched|0.5107725|0.5079435|−0.0028290|−0.0016054|−0.0012236|0|0|
|ETTh1 DLinear|online_fixed_ridge|0.5097277|0.5090916|−0.0006360|+0.0001816|−0.0008176|0|2|
|[ETTh1 OLinear](fixed/ETTh1_OLinear_96/by_seed.csv)|online_fixed|0.5160819|0.5177046|+0.0016227|+0.0016784|−0.0000557|3|2|
|ETTh1 OLinear|online_fixed_matched|0.5166526|0.5177046|+0.0010520|+0.0017252|−0.0006732|3|3|
|ETTh1 OLinear|online_fixed_ridge|0.5171437|0.5176523|+0.0005086|+0.0007890|−0.0002804|2|3|
|[ETTh1 PatchTST](fixed/ETTh1_PatchTST_96/by_seed.csv)|online_fixed|0.5056425|0.5034957|−0.0021468|−0.0023519|+0.0002052|0|0|
|ETTh1 PatchTST|online_fixed_matched|0.5053730|0.5034957|−0.0018773|−0.0021809|+0.0003036|0|1|
|ETTh1 PatchTST|online_fixed_ridge|0.5030202|0.5027352|−0.0002850|−0.0004654|+0.0001804|0|2|
|[Weather DLinear](fixed/weather_DLinear_96/by_seed.csv)|online_fixed|0.2705828|0.2706428|+0.0000600|+0.0000577|+0.0000024|2|5|
|Weather DLinear|online_fixed_matched|0.2706712|0.2706428|−0.0000283|−0.0000317|+0.0000034|1|4|
|Weather DLinear|online_fixed_ridge|0.2698880|0.2700053|+0.0001173|+0.0001156|+0.0000017|3|6|
|[Weather OLinear](fixed/weather_OLinear_96/by_seed.csv)|online_fixed|0.2490769|0.2491915|+0.0001146|+0.0001121|+0.0000024|3|8|
|Weather OLinear|online_fixed_matched|0.2491231|0.2491915|+0.0000683|+0.0000652|+0.0000031|3|8|
|Weather OLinear|online_fixed_ridge|0.2479170|0.2482128|+0.0002959|+0.0002983|−0.0000024|3|8|

ETTh1 中，控制月初校准后，动态混合在 DLinear、PatchTST 上占优，固定混合在 OLinear 上占优。限岭后分组差距更小。DLinear 限岭的动态优势来自高频细分，固定低频实际略好。PatchTST 限岭则由低频动态分组带来净收益。Weather DLinear 固定限岭虽在三个 seed 的全期均值上占优，逐月只赢一半。

Weather OLinear 上，固定限岭在三个 seed 和 8 个月中都胜过动态限岭，差距几乎全部来自低频。两个数据集的 OLinear 都偏向固定分组。五项任务的动态回放与主实验逐起点误差记录最大差为 1.78 × 10⁻¹⁵ 以下，全部输入与制品回执已复核。

## 复现和制品

在仓库根目录执行以下命令。使用既有训练锁和评价锁。

~~~bat
python cross_fixed.py ETTh1_DLinear_96 ETTh1_OLinear_96 ETTh1_PatchTST_96 weather_DLinear_96 weather_OLinear_96
~~~

[脚本](../cross_fixed.py)将各任务结果写到 fixed 下同名目录。summary.csv、by_seed.csv、by_fold.csv、by_fold_seed.csv 分别按全期、seed、时段、时段和 seed 汇总起点均值。每段另存 origins.csv.gz 和各 seed 的 plans_*.json.gz。receipt.json 记录代码、输入、结果哈希和动态回放最大误差。

列名带 fixed_advantage 的差值均为正时固定组更好。MSE 和 MAE 取动态误差减固定误差，低高频收益取固定贡献减动态贡献。胜数只用作配对描述，同一起点上的三个 seed 共享观测。
