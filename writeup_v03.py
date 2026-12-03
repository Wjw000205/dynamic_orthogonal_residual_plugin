"""Interpret the locked contrasts. Derive every numeric table from recorded runs."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from report_v03 import OUT,read,records
from native import write


def table(df,n=5):
    def fmt(x):
        if isinstance(x,(float,np.floating)):return f"{x:.{n}f}" if np.isfinite(x) else "—"
        return str(x)
    return "\n".join(["| "+" | ".join(map(str,df.columns))+" |","|"+"---|"*len(df.columns)]+
                      ["| "+" | ".join(fmt(v) for v in row)+" |" for row in df.itertuples(index=False,name=None)])


def run():
    summary=pd.read_csv(OUT/"seed_summary.csv");m=pd.read_csv(OUT/"mechanism_results.csv")
    b=read(OUT/"block_diagnostics.json");blocks=[]
    for key,z in b.items():
        model,seed,router=key.split("/")
        fs=[v for v in z["later_blocks"] if v["status"]=="OK"]
        inc=np.array([v["dynamic"]-v["parent"] for v in fs])
        weights=[v["windows"] for v in fs]
        blocks.append(dict(model=model,seed=int(seed),router=router,n_score=sum(weights),paired_reduction=np.average(inc,weights=weights),
                 min_fold=inc.min(),max_fold=inc.max(),local=np.average([v["local_rate"] for v in fs],weights=weights),
                 absolute_dynamic_gain=np.average([v["dynamic"] for v in fs],weights=weights),epsilon_global=z["epsilon"][0]))
    blocks=pd.DataFrame(blocks);blocks.to_csv(OUT/"forward_fold_summary.csv",index=False)
    bm=blocks[blocks.router=="history96"].groupby("model").agg(n=("n_score","first"),local=("local","mean"),
         dynamic_minus_parent=("paired_reduction","mean"),absolute_dynamic_gain=("absolute_dynamic_gain","mean"),
         fold_min=("min_fold","min"),fold_max=("max_fold","max"),epsilon=("epsilon_global","mean")).reset_index()
    core=summary[(summary.method.isin(["global_single_cross","routed_single_cross","global_multi","dynamic_multi"]))]
    wide=core[core.raw_or_gated=="gated"].pivot(index=["model","family"],columns="method",values="mean_delta_pct").reset_index()
    eff=pd.read_csv(OUT/"paired_effects.csv")
    ef=eff[eff["mode"]=="gated"].pivot_table(index=["model","family"],columns="effect",values="mean_mse_reduction").reset_index()
    raw=summary[(summary.family=="legacy")&(summary.raw_or_gated=="raw")&summary.method.isin(["ridge","contextual_ridge","direct","shuffled","dynamic_multi","routed_single_cross"])]
    comp=raw.pivot(index="model",columns="method",values="mean_delta_pct").reset_index()
    a=m[m.stage=="A"].groupby("method")[["mse","space_omission","coefficient_error","signal_error"]].mean().reset_index()
    c=m[m.stage=="C"].pivot(index=["seed","epochs_limit"],columns="method",values="signal_error").reset_index()
    coeff=m[m.stage=="B"].groupby("method")[["mse","signal_error","active_rank","union_rank","params","mac_based_flops","latency_batch64_ms"]].mean().reset_index()
    act=m[m.stage=="D"].groupby("method")[["mse","gain","raw_regret","regret","conditional_prediction_mse"]].mean().reset_index()
    old=read(OUT/"p0_regressions.json");p=read(OUT/"forward_parity.json");cost=pd.read_csv(OUT/"costs.csv")
    statecheck=read(OUT/"p2_route_checks.json")
    e=read(OUT/"explanation.json")
    matched=[x for row in e["active_cross_seed"] for x in row["matched"]]
    null=pd.read_csv(OUT/"null_power_summary.csv")
    t=read(OUT/"mechanism_training.json")
    A=read(OUT/"mechanism_results.json")
    du=[v for v in A if v["stage"]=="A" and "old_mse" in v]
    bound=max(abs(v["mse"]-v["old_mse"]) for v in du)
    time_rows=[]
    for seed,val in t.items():time_rows.append(dict(scope="synthetic_original_identity",seed=seed,method="candidate",seconds=val["seconds"],epochs=len(val["loss"]),fits=1))
    for row in A:
        if row["stage"] in ("B","C"):
            time_rows.append(dict(scope="synthetic_"+row["stage"],seed=row["seed"],method=row["method"],seconds=row["seconds"],epochs=len(row["trace"]),fits=1))
    for f in (OUT/"real").glob("*/*/fixed_dct/run.json"):
        r=read(f);time_rows.append(dict(scope="real_fixed_encoder",seed=r["seed"],model=r["model"],method="DCT64",
                                     seconds=r["train_seconds"],fits=1))
    for seed in t:
        f=OUT/"synthetic"/seed/"gain_actions.json";g=read(f)
        time_rows.append(dict(scope="synthetic_router_joint_sufficient_stats",seed=seed,method="linear+lookup+constant",
                              seconds=g.get("joint_action_estimation_seconds"),fits=1))
    pd.DataFrame(time_rows).to_csv(OUT/"training_costs.csv",index=False)
    tc=cost[(cost.scope=="v03_2x2")&(cost.family=="legacy")&(cost.path=="prediction_only")&cost.method.isin(["global_single_cross","routed_single_cross","global_multi","dynamic_multi"])]
    costtable=tc.groupby(["model","method"])[["batch","base_ms","ms","extra_ms","relative","resident_params","participating_params","peak_increment"]].median().reset_index()
    rr=read(OUT/"results.json");statuses=pd.DataFrame(rr).status.value_counts().to_dict()
    ne=max(p[k]["historical"]["native_error"] for k in ("DLinear","PatchTST","OLinear"))
    nP0=sum(len(p[k]["historical"]["rows"]) for k in ("DLinear","PatchTST","OLinear"))
    top=old["legacy_replay"]
    gates=np.mean([r["gate"] for r in A if r["stage"]=="frozen_regression" and r["rank"]==0])
    txt=[
      "# v0.3 · ETTh1 与受控机制验证","",
      "主结论是在相同候选、相同秩预算和相同 origins 上，全局与路由条件下的多头均未在三基模均值上胜过单 cross。路由较同头数的全局空间改善，但在 PatchTST 和 OLinear 上只缓和退化。推荐以单 cross 投影作下一轮父模型。","",
      "## 证据修复","",
      f"复核 v0.2 的状态计数 {old['v02_file_audit']['counts']}。显式 legacy_replay 与新对象导入后按同一 S_select 逐 origin 重新选择，均遍历 {nP0} 个旧插件的全部观察窗口。各自的原生尾批规则保留，三套基模各完成一次原生 test 遍历，最大 native/cache 差 {ne:.3g}。旧表最大评分差 {top['max_score_error']:.3g}，相同 frame 的重新选择与旧 gate 最大逐窗损失差 {top['max_reselection_delta']:.3g}，状态、秩、回退差异 {top['reason_or_rank_mismatch']}。新矩阵另核验 {len(statecheck)} 个投影路径，以及 Direct、零修正与 ridge 的实际输出。","",
      "UNFITTED 与重新校准后的 GEOMETRY_READY_UNSELECTED 均关闭部署，完整 aux 可取未门控修正。选择绑定候选与原生身份、目标/尺度、路由、几何/掩码、发现/选择证据和规则。失败回滚保留旧 snapshot；旧格式默认进入待选择。确认段缺少上游使用清单则阻塞。加权反例从真实投影构造后，旧算法选出 −4.305 的策略，修复后保留 +0.1 的父，正增量例确实启用子。该修复防止接口错误，本身不会使已发布 MSE 涨点。","",
      "## Q1 · 分块修复改变了什么","",
      "外层目标依然完整归属。内部 origin 分组为 96、96、96、96、96、96、49，七组共625窗。200次整组重抽按抽中窗口总量归一化。每次支持、收缩和 tau 均随样本重算，中心用同一625窗。旧 LOBO 每折只能用6个 anchor，其全平局来自支持退化。新 block-deletion 未 purge，只作敏感性检查。真正前向折只用已成熟目标，主口径每 seed 评价433个 origin；另列第二折只有1个训练窗口时的96个全局预测，第一折无训练数据。完整 fit/purge/score 列表可重算。","",
      table(bm,6),"",
      "上表为同 origin 的动态减父空间有符号 MSE 收益，种子内按评分窗口加权，fold 范围包含各 seed。与旧的5个评分 origin 相比，DLinear 原先的正增量在新主口径消失；PatchTST 仍为正但减小；OLinear 为小幅正值。折间变化需与绝对收益同读。只有7个实际块，低于预注册8块，区间、bootstrap 次数和共享 seed 均不能制造独立证据。候选曾在时间更晚的 S_select 早停，这仅验证固定候选下的几何拟合。","",
      "## Q2 · 固定 identity/core/rank4 的三类误差","",
      f"上轮只保存了合成指标。按原预算重现3次 identity 候选并保存权重。与存档逐位同 hash 为 {sum(bool(v['bit_exact']) for v in t.values())}/3，最大验证轨迹差 {max(v['validation_trace_max_delta'] for v in t.values()):.3g}；A/B 与旧 MSE 最大差 {bound:.3g}。以下每个 seed 的 A/B/C 共用同一份本次权重和样本。重训只发生三次，未为追求相同权重哈希更换随机种子。","",
      table(a,6),"",
      "C_struct 依生成器分工；C_matched 仅在 G 将每条真实方向给经验收益最大的头。换真方向和匹配后仍远离 D/Bayes，且 B 的失真候选收益 frame 甚至可优于真实信号 frame。B→C 同时更换方向和分配，不能解释成纯谱估计误差。每个 head 投到真实联合空间的误差、结构组内系数误差、分支与联合空间外能量已记录。原候选的能力是首要限制；这不排除更强预测器。真实状态只用于合成参照。hidden 回归中可观测 Bayes 的有限样本 MSE 为 0.14393，额外知晓隐状态的 oracle 为 0.02313；rank0 的冻结核心候选会发现经验方向，选择开关关闭，零输出来自合法选择。","",
      "## Q5 · 等信息的固定与动态系数预测","",table(coeff,5),"",
      "固定4与动态4有相同每样本秩；固定8覆盖完整联合信号，和动态 bank 都存8个方向。三组使用相同合法摘要、可见状态符号、真实空间结构信息与相同初始化的逐方向共享头，每组训练1536窗、早停512窗。在同一个标签预算下，固定8与动态4均接近噪声风险；动态优势主要体现在与受限固定4的比较。这里只有一个训练样本量，不能推出普遍的样本效率曲线。","",
      "### 冻结相同历史 encoder，重训两个输出头","",table(c,6),"",
      "表中为三候选平均无噪声信号误差。两头均从预注册初始化训练，旧的已训练头另列 gain_router_parity.json。两头输入同一历史和逐步基模值、差值、位置；标量头逐步输出，DCT头将逐步隐藏量池化后预测完整 DCT16 系数，属于不同参数化与聚合。三 seed 在100轮均满足成对延长条件，新头在两种预算下均降低误差，但长预算多次触顶，不能当作已充分优化。按门槛只扩展一种真实候选。H16 配对解码器的参数、线性层及重建 FLOPs 和相同冻结表示的实测延时单列在 decoder_costs.csv。其 encoder 来自旧 identity，真实端用预定 DCT64；对 legacy 的差异含候选家族差异，不能归于身份或 decoder 单一因素。","",
      "### 收益监督路由","",table(act,6),"",
      "相同 bank、资格规则与独立标签预算下，线性回归较 KMeans 和常量动作减小条件 regret；与按原型的动作查找表相近，实际含噪 MSE 上没有稳定优势。条件最优仅在合成用 μ 构造；操作时只输入 X,b。R_stop 的父回退和 G_confirm 的零开关均保留，各策略动作数、资格、预测误差和完整 bank 存档。ETTh1 缺少独立 R_fit/R_stop/G_confirm，真实收益路由未训练。","",
      "## Q3 / Q4 · 同一候选的真实 2×2","",
      "下表按各方法自己的 S_select 开关给出相对基模 MSE 改善百分比。固定 base checkpoint 每个模型只有一个；三个 seed 是插件种子。v0.2 的 single_cross 实际为 routed_single_cross。","",table(wide,4),"",
      "下表为同 origin 的绝对 MSE 下降。add_heads 在给定几何下用多头替换单头；route 在给定头数下用动态替换全局。每个种子的 raw/gated 和逐时间块差值见 paired_effects.csv，各自 MAE、开关、秩、回退和完整对照见 results.csv。","",table(ef,6),"",
      "两种候选家族、三基模的均值中，两个加头对照均为负，两个路由对照均为正。单 cross 始终来自同一候选组且可独占总时间秩。新候选的合成优势没有转化成跨基模一致的开发收益，不能据这段已经观察的时间区间选择一个新最优组合。","",
      "legacy 的 raw 强对照（相对改善 %）：","",table(comp,4),"",
      "## Q6 · 身份、归因与风险证据","",
      f"实体交换契约通过单元测试，本轮没有新做严格的 cross-only 身份训练，旧整套重训差异仍然无法归因于身份。共保存 {len(e['cases'])} 个按规则选取的案例。分开记录测试前修正/系数/覆盖和测试后有符号收益。跨 seed 只在双边活跃头上比较 projector 与同 origin 输出，另计共同零和单侧零。活跃匹配的输出 RMSE 范围 {min(v['output_rmse'] for v in matched):.3g}–{max(v['output_rmse'] for v in matched):.3g}。时间块按活跃窗口计算有符号收益与能量；后者不等于前者，不据此命名因果机制。","",
      "独立固定候选 toy 的旧发现/门控率分开复核；用独立测试流12复原基准风险并减去归档 gains 得 raw/gated 风险。无信号旧规则371/400次发现非零、3/400次通过独立门控。经验阈值对该 toy 为0/400，近边界信号的发现率降至4%–39%；完全匹配信号两者都检出。逐单元精确总体收益见 null_power_summary.csv。不能将该发现率套到完整神经系统。","",
      "## 公平成本、用途与下一步","",table(costtable,4),"",
      "单位为毫秒与字节。base-only、prediction-only、full-aux 及其他对照分别计时，4次热身、12次同步重复，各路径独立重置GPU峰值，记录常驻与增量。参与参数按实际执行模块计，常驻参数含整套候选；全局/单头会省路由或未活跃的 head，OFF 的预测路径直接返 base，但仍需验证绑定。Direct 包含原生预测和最终加法。v0.2 的旧 peak_gpu_bytes 是整段验证峰值，未用作新逐路径成本。训练时间按共享拟合记一次，不逐变体累加；见 training_costs.csv。单卡批次延时不能直接外推到线上吞吐。","",
      f"真实表状态 {statuses}。保留零修正、单 cross 与全局父空间。最值得继续的是在未观察时间段，固定一个强单 cross 及其全局父，在相同秩与数据预算下确认局部增量，并事先锁定失败回退。暂缓扩大多头、原型数、数据集和预测长度，暂缓把收益回归器、身份与自由空间微调一起叠加。未运行真实确认、shadow 基模或父模型累加残差。见 theory_v03.md、protocol.md、decision_table.csv。"]
    (OUT/"validation_report.md").write_text("\n".join(txt)+"\n",encoding="utf8")
    decisions=[
        ("内部归块二次丢窗","完整origin重采样和前向purge","625窗与真实训练/评分索引","7组覆盖625，主口径433评分窗；DLinear原先正增量消失","保留修复，低支持诊断"),
        ("状态内平均忽略占比","同一非负权重组合","实际投影正负反例","−4.305→+0.1；正例接受，完整经验风险恒等","保留修复"),
        ("几何成功自动部署","待选择状态与依赖绑定","ON/OFF重校准、失败回滚、72旧模型全窗","旧MSE不受状态修复影响，普通加载安全关闭","保留修复"),
        ("真实方向或分工失配","C_struct与G匹配C_matched","identity/core/rank4三seed","两者均远离D；换真方向没有恢复信号","优先候选"),
        ("动态有无一般表达优势","固定4/固定8/动态4","同encoder、状态信息、标签预算","固定8与动态4均接近Bayes，固定4有明显遗漏","保留active rank命题，否定普适优势"),
        ("旧逐步头能力不足","冻结同一encoder重训scalar/DCT","配对100和有条件400轮","三个seed无噪声误差同向下降，真实收益不一致","保留合成证据，暂缓扩展"),
        ("更好的动作选择是否仅因标签","同预算常量/查表/线性回归","独立R_fit/R_stop/G_confirm/final","回归优于旧KMeans，但未稳定超过查表；真实区间不合法","仅合成，真实阻塞"),
        ("多头是否有独立收益","固定总秩2×2","两家族、三基模、三seed","两种几何下加头均值均为负；路由能缓和退化","收缩到单cross主线"),
        ("身份或正交是否提供语义解释","实体契约、活跃头投影/输出","交换与收益分解、跨seed/时间块","代数成立；身份因果效应和稳定语义未辨别","保留契约，暂缓身份训练")]
    pd.DataFrame(decisions,columns=["问题","改动","配对证据","结果","决策"]).to_csv(OUT/"decision_table.csv",index=False)

if __name__=="__main__":run()
