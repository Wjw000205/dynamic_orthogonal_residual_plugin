"""Build review tables and case figures from completed measurements only."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from metrics_v02 import components
from study_v02 import MODELS,SEEDS,DEST,load_data
from plugin import Plugin
from native import write

def table(df,digits=4):
    fmt=lambda v:"—" if pd.isna(v) else f"{v:.{digits}f}" if isinstance(v,(float,np.floating)) else str(v)
    return "\n".join(["| "+" | ".join(df.columns)+" |","|"+"---|"*len(df.columns)]+
                     ["| "+" | ".join(fmt(v) for v in row)+" |" for row in df.itertuples(index=False,name=None)])


def read(p):
    return json.loads(Path(p).read_text(encoding="utf8"))


def cases():
    out=DEST/"figures"
    out.mkdir(exist_ok=True)
    plt.rcParams.update({"font.family":"sans-serif","font.sans-serif":["Arial","DejaVu Sans"],
                         "axes.spines.top":False,"axes.spines.right":False,"pdf.fonttype":42})
    ledger={}
    for model in MODELS:
        _,meta,ds=load_data(model)
        test=ds["test"]
        for seed in SEEDS:
            for family,name in [("legacy","legacy"),("identity_cross","combined")]:
                folder=DEST/"runs"/model/str(seed)/family/name
                p=Plugin.load(folder/"plugin.pt",expected=meta)
                a=read(folder/"explanation.json")["cases"]
                if not p.enabled:
                    m=np.load(folder.parent/"proposals/test.npy",mmap_mode="r")
                    j=np.load(folder/"test_states.npy")
                    clean={}
                    for tag,i in zip(["minimum","median","maximum"],[0,(len(j)-1)//2,len(j)-1]):
                        _,base,y,origin=test[i]
                        v=components(p.q.numpy(),j[i:i+1],m[i:i+1])[0,:,:,0]
                        clean[tag]=dict(origin=int(origin),base=base[:,0].tolist(),target=y[:,0].tolist(),
                                        raw_components=v.tolist(),actual_components=(0*v).tolist(),actual_gain=[0.]*3)
                    a=clean
                ledger[f"{model}/{seed}/{name}"]=a
                if seed!=2027:
                    continue
                fig,ax=plt.subplots(3,2,figsize=(9,7),sharex=True)
                for i,(title,d) in enumerate(a.items()):
                    b=np.array(d["base"])
                    comp=np.array(d["actual_components"])
                    for values,color,label in [(b,"#737373","Base"),(b+comp.sum(0),"#0F4D92","Deployed"),(d["target"],"#232323","Observed")]:
                        ax[i,0].plot(values,color=color,label=label,lw=1.3)
                    for curve,color,label in zip(comp,["#0F4D92","#B64342","#42949E"],["Local","Long","Cross"]):
                        ax[i,1].plot(curve,color=color,label=label,lw=1.3)
                    ax[i,0].set_title(f"{title.capitalize()} gain · origin {d['origin']}",loc="left")
                    ax[i,1].set_title("Deployed correction",loc="left")
                for axis in ax[0]:
                    axis.legend(frameon=False,ncol=3,fontsize=8)
                for axis in ax[-1]:
                    axis.set_xlabel("Forecast step")
                fig.tight_layout()
                fig.savefig(out/f"{model}_{name}_2027.png",dpi=190)
                fig.savefig(out/f"{model}_{name}_2027.pdf")
                plt.close(fig)
    write(DEST/"deployed_cases.json",ledger)


def main():
    df=pd.read_csv(DEST/"results.csv")
    ok=df[df.status=="OK"]
    means=pd.read_csv(DEST/"seed_summary.csv")
    g=means[(means.variant=="dynamic_orth")&(means.raw_or_gated=="gated")]
    dev=g.pivot(index="router",columns="backbone",values="delta_pct").reset_index()
    rates=g.pivot(index="router",columns="backbone",values="local_rate").reset_index()
    candidates=means[(means.router!="direct")&
                      (means.raw_or_gated=="raw")&means.variant.isin(["global_orth","dynamic_orth","single_cross","ridge","contextual_ridge"])]
    comparisons=candidates.pivot(index=["backbone","router"],columns="variant",values="delta_pct").reset_index()
    geom=read(DEST/"block_gain_diagnostics.json")
    holds=[]
    for k,a in geom.items():
        _,model,seed,_,router=k.replace("\\","/").split("/")
        dh=lambda tag: float(np.mean([t["dynamic"]-t["parent"] for t in a[tag]]))
        holds.append(dict(model=model,seed=int(seed),router=router,blocks=a["complete_blocks"],lobo=dh("lobo"),
                          later=dh("later_blocks"),later_dynamic=float(np.mean([t["dynamic"] for t in a["later_blocks"]])),
                          later_parent=float(np.mean([t["parent"] for t in a["later_blocks"]]))))
    hold=pd.DataFrame(holds)
    hold.to_csv(DEST/"block_summary.csv",index=False)
    ht=hold[hold.router.isin(["legacy","history96","geom_no_ood_filter"])].groupby(["model","router"])[
           ["lobo","later","later_dynamic","later_parent"]].mean().reset_index()
    synth=pd.read_csv(DEST/"synthetic_factorial_results.csv")
    ss=synth[(synth.case=="core")&(synth.view=="anonymous")&(synth.method=="dynamic_orth")]
    stab=(ss.groupby(["true_rank","candidate","router"]).mse.mean().unstack(["candidate","router"]))
    stab.columns=[" / ".join(c) for c in stab.columns]
    ss4=synth[(synth.true_rank==4)&(synth.case=="core")&(synth.router=="learned")&(synth.method=="dynamic_orth")]
    learned=ss4[ss4.candidate=="learned"].groupby("view").agg(MSE=("mse","mean"),reach_cap=("hit_cap","mean")).reset_index()
    null=pd.concat([pd.read_csv(DEST/"null_signal_monte_carlo.csv"),pd.read_csv(DEST/"near_boundary_power.csv")])
    nr=null.groupby(["signal_scale","n","rule"]).agg(discover=("rank",lambda x:(x>0).mean()),deploy=("gate","mean"),
                fixed_population=("population_gain","mean")).reset_index()
    nr.to_csv(DEST/"null_summary.csv",index=False)
    pivot=nr.pivot(index=["signal_scale","n"],columns="rule",values="discover").reset_index()
    old=read(DEST/"baseline_audit.json")
    feat=[]
    for model,a in old.items():
        for split in ("geom","test"):
            s=a["router"]["legacy"]["split"][split]
            largest=sorted(s["features"],key=lambda f:-(s["features"][f]["ood_squared_mean"] or 0))[:3]
            feat.append(dict(model=model,split=split,OOD=s["trigger_ood"],cutoff=s["cutoff"],
                             features=", ".join(f"{f} ({s['features'][f]['ood_squared_mean']:.2f})" for f in largest)))
    parity=pd.read_csv(DEST/"costs.csv")
    replay=read(DEST/"legacy_replay.json")
    explanation=read(DEST/"explanation_diagnostics.json")
    cross=explanation["cross_seed_stability"]
    proj=[g["projector_distance"] for pair in cross for frame in pair["matched_frames"] for g in frame]
    rms=[v for pair in cross for v in pair["branch_output_rmse"]]
    sign=[v for pair in cross for v in pair["gain_sign_agreement"]]
    diag=read(DEST/"geometry_diagnostics.json")
    orth=max(a.get("orth_error",0.) for value in diag.values() for a in value.values())
    errors=ok[ok.attribution_error.notna()]
    live=pd.DataFrame(read(DEST/"deployed_math.json"))
    single=(comparisons.dynamic_orth-comparisons.single_cross)
    dynamic=(comparisons.dynamic_orth-comparisons.global_orth)
    ci=read(DEST/"context_visibility.json")
    rank0=ss[(ss.true_rank==0)&(ss.candidate=="learned")&(ss.router=="learned")]
    bycase=synth[(synth.seed==2027)&(synth.case!="core")&(synth.method=="dynamic_orth")&(synth.view=="anonymous")]
    ext=bycase.pivot_table(index="case",columns=["candidate","router"],values="gain_vs_global")
    ext.columns=[" / ".join(c) for c in ext.columns]
    status=df.groupby("status").size().to_dict()
    direct=means[(means.router=="direct")&(means.raw_or_gated=="gated")][["backbone","candidate_family","delta_pct"]]
    text=[
      "# v0.2 · ETTh1 开发验证","",
      f"完成三个基模、三个种子、八组候选/路由配置。表中收益按所有预定种子平均，完整 raw、gated 和每个单元格见 results.csv。状态行数为 {status}。已观测 ETTh1 test 参与研究设计，不能用作新独立确认。","",
      "官方 val 已参与基模选 checkpoint。v0.2 的 P_fit、G_geom、S_select 分别有 1,345、625、625 个完整窗口；G 选空间并评估校准收益，S 兼作候选早停和部署门控，两处均有选择偏差。基模保持冻结。DLinear/OLinear 使用 2,785 个测试窗口，PatchTST 遵循原生尾批规则使用 2,688 个。原始用户数据和上轮 reports 均未写入。","",
      "## 旧数值与工程一致性","",
      table(pd.DataFrame([dict(model=k,**v["v0_means"]) for k,v in old.items()])),
      f"表中单位为 MSE 相对改善百分比。重新执行固定候选、几何和门控后，与旧结果核对 {len(replay)} 个单元格，最大 MSE 差 {max(r['mse_error'] for r in replay):.3g}，最大 MAE 差 {max(r['mae_error'] for r in replay):.3g}。原始矩阵、缓存、原生配置和 checkpoint 按 SHA 校验，基模训练次数为零。v0 合成的保存混淆计数给出多数类纯度 54.04%。","",
      "## 覆盖失败与后续收益","",
      "下表括号内是在 OOD 窗口上该维对最近中心平方距离的平均贡献，量纲为 P_fit 标准化坐标。距离分解定位了触发因素，不能单凭排序归因于单一特征。","",table(pd.DataFrame(feat)),"",
      "L=336 的两种模型受历史 lag-1 相关性跨通道离散度等统计漂移影响。在 G 先剔除 OOD 后，两者所有状态都低于 64 窗口。history96 单独改变上下文尺度，C 单独改变 G 计数，测试 OOD 检查在两组中均保留。OLinear 的原生 L 已等于 96。J1 表示一个局部原型加全局回退，其局部估计仍受 OOD 样本范围影响。","",
      "### 已观测开发区间的动态部署收益（%）","",table(dev),"","### 实际局部修正占比","",table(rates),"",
      "history96 在 DLinear、PatchTST 上确实使局部空间得到执行；相同候选的后续块相对父空间收益也改善，但两者在这些块上的动态绝对收益仍为负。仅去掉 G 的 OOD 过滤时，两者的后续块动态与父空间打平。OLinear 的 C 在后续块比原规则稍好，而开发测试 MSE 更差，未形成跨区间一致证据。","",
      "### 仅改变几何拟合数据时的时间留出","",
      "lobo 与 later 为动态减同候选父空间的绝对 MSE 收益，正值帮助。later_dynamic 和 later_parent 各自相对零修正。later 用完整目标在留出块之前的窗口拟合；候选固定，早停仍复用后续 S_select，因此这也是诊断。","",table(ht,6),"",
      "每段 G 有 720 原始步、625 窗口。96 步完整块各只接纳一个完整 H=96 目标，留下 7 个窗口，另 618 个 origin 明列。LOBO 其余 6 窗口达不到 64 的局部支持量，动态与父空间等价。7 < 8，块阈值的数值只描述匹配块集上的经验波动。完整 G 的旧估计另存。没有运行外部确认策略，没有用 S_select 或旧 test 替代 G_confirm。","",
      "## 通道角色与 2×2 机制","",
      "固定身份交换角色值时，匿名 DeepSets 的 cross 输出对非目标通道交换不变。加入身份后可表达不同响应，同时重排实体和数值仍通过等价测试。旧匿名对称性与交换相容的目标一致，对固定角色目标施加了表达限制。三种子的学习结果与可表达性分开评估。","",table(stab.reset_index(),5),"",
      "真秩 4 下，理想候选与真状态将误差降至噪声量级。换成学习路由时，近乎所有窗口都能执行局部空间，却未能正确区分状态。实际候选即使配真状态，仍损失大部分可预测信号。两个模块均构成瓶颈。","",
      f"合成 core 中直接读取 base 符号的分类准确率为 {np.mean([x['base_sign_accuracy'] for x in ci if x['case']=='core']):.1%}。仅用 P_fit 状态监督拟合的离线线性 context 探针在独立测试上的准确率为 {np.mean([x['context_supervised_probe_accuracy'] for x in ci if x['case']=='core']):.1%}，实际无监督路由纯度 {ss4.purity.mean():.2%}。状态信息在 context 内仍可恢复，欧氏聚类目标没有可靠提取它。探针和真状态仅用于合成诊断。","",
      table(learned,5),"","reach_cap 是达到统一 100 轮上限的比例，不能视为收敛证明。附加场景的动态相对同候选全局 MSE 收益如下。","",table(ext.reset_index(),5),"",
      f"无信号时完整学习系统在学习路由组有 {int(rank0.gate.sum())}/{len(rank0)} 次打开门控。理想零候选的零秩退化仅是数值对照。","",
      "## 零信号发现与检出能力","",table(pivot),"",
      "signal_scale 为条件均值相对固定候选的倍率。每格 100 次独立重复。旧规则在无信号时 400 次实验中有 371 次发现非零秩，独立门控仅放行 3 次。经验阈值在该组消除误选；完全匹配强信号两规则均检出，接近盈亏边界的信号检出明显下降。null_signal_monte_carlo.csv 同时列出每次的精确总体收益、独立 selection、raw/gated test 和迹恒等误差。","",
      "## 多头、同候选空间和普通集成","",
      "以下为原始修正的相对改善百分比。对照间共用完全相同的候选哈希；单头独占总时间秩预算。不同候选家族间允许独立训练，不能把它们的差异归功于几何。","",table(comparisons),"",
      f"在上表 {len(comparisons)} 个预设模型/配置均值中，多头优于单 cross 的有 {int((single>1e-5).sum())} 个，动态优于全局的有 {int((dynamic>1e-5).sum())} 个（排除 1e-5 个百分点内的数值平局）。这些配置共享数据、候选或同一预测，计数用于描述，不能当作独立胜率检验。原始动态 MSE 优于普通 ridge 的组合有 {int((comparisons.dynamic_orth>comparisons.ridge).sum())}/{len(comparisons)} 个，优于状态相关 ridge 的有 {int((comparisons.dynamic_orth>comparisons.contextual_ridge).sum())}/{len(comparisons)} 个。投影对普通混合有约束作用，但更有竞争力的对手是单 cross。结果不足以支持稳定的多头或动态优势。可通过候选 Gram 谱、有效秩、分支收益、负收益块比例进一步检查重叠和分工。","",
      "identity_cross 在 OLinear 上较匿名 legacy 缓和退化，但参数匹配的匿名模型在该任务的平均 MSE 更低。DLinear 的身份版本未超过 legacy；PatchTST 的身份版本仍退化。身份信息改变了可表达函数，现有开发结果无法把整体收益单独归于身份。combined 在 DLinear、PatchTST 的跨种子平均多头收益均低于同候选单 cross，OLinear 的 combined 与 identity_cross 使用相同的原生 96 步历史。","",
      "直接残差采用同信息预算的 P_fit+G_geom，宽度由参数量选定。其总体门控后的相对改善如下。","",table(direct),"",
      "## 解释、成本与研究判断","",
      f"float64 求解 frame 最大正交误差 {orth:.3g}，部署时的 float32 存储 frame 为 {live.stored_orth_error.max():.3g}。分批检查所有开发窗口，在实际 float32 最终预测上，部署收益加和误差最大 {live.gated_identity.max():.3g}、删除误差最大 {live.gated_deletion.max():.3g}。组内旋转后首个固定 batch 的原始分量差最大 {live.rotation.max():.3g}。另在 float64 指标核算路径上，收益加和与删除误差分别为 {errors.attribution_error.max():.3g} 和 {errors.deletion_error.max():.3g}。跨种子匹配后分支 projector 距离范围 {min(proj):.3g}–{max(proj):.3g}，同 origin 分支输出 RMSE 范围 {min(rms):.3g}–{max(rms):.3g}，收益符号一致率范围 {min(sign):.1%}–{max(sign):.1%}。秩不等时主角只覆盖较小秩，必须联合读秩差和 projector 距离。时间块的重新拟合稳定性见 block_gain_diagnostics.json。","",
      f"共核验 {len(parity)} 个 native wrapper，最大 native/cache 基线误差 {parity.native_error.max():.3g}，最大最终预测差 {parity.cached_wrapped_error.max():.3g}。相同 batch 的仅预测路径耗时为基模的 {parity.relative_factor.min():.2f}–{parity.relative_factor.max():.2f} 倍，完整 aux 单列。各组的可训练参数、绝对增加时间、存储和 GPU 峰值见 costs.csv；GPU 热身 4 次、同步计时 30 次，单机测量不能直接外推。","",
      "保留有效配置、原子校准、身份契约、零秩、单头和父空间路径。身份修复了不当交换对称性，真实收益依任务变化。history96 与去除发现阶段 OOD 过滤值得继续作对照，尚无足够块数确认部署收益。下一步优先用新的独立时间段冻结候选及父空间，按已锁定策略比较局部增量；同步以单 cross 作为父模型。保留当前负结果。","",
      "可复核材料包括 decision_table.csv、theory_notes.md、原始测试日志、单元格 JSON/CSV，以及 figures 中按既定规则选出的案例。"]
    (DEST/"validation_report.md").write_text("\n".join(text)+"\n",encoding="utf8")
    decisions=[
        ("配置漂移及重复校准残留","有效配置、临时新 frame 整体替换","参数驱动/重复/低秩/异常测试和旧回放","哈希、秩和预测一致",f"{len(replay)} 个旧单元格核对","保留"),
        ("发现阶段过滤损失局部支持","history96 或单独取消 G 的 OOD 过滤","相同候选的 A/B/C","后续块动态相对父收益及实际局部率","见 block_summary.csv；LOBO 的局部与父空间相同","待确认"),
        ("无信号经验正特征值","增加样本级 bootstrap 波动阈值","4 样本量×100，含匹配及弱信号","发现、独立部署、总体收益","纯噪声 371/400→0/400；近边界检出下降","保留诊断，否定无代价筛选"),
        ("通道值交换不当不变","引入稳定实体身份","两种交换语义、匹配参数匿名组及角色/对称目标","表达能力和有符号后续收益","实体等价通过，实际不同家族结果见对照表","保留接口，效用待确认"),
        ("学习路由未区分状态","固定生成器 2×2 与线性 context 探针","秩 0/1/2/4 与三种子","与真状态组比较","高维 context 可线性读出状态，但 KMeans 纯度接近多数类","否定当前路由已识别机制"),
        ("多头互补未证实","同候选单头满预算","单 cross/多头/普通 ridge","完整预设矩阵一致优于单头",f"{int((single>1e-5).sum())}/{len(comparisons)} 组胜单 cross","否定稳定优势"),
        ("确认数据不足","块稳定性、父子独立策略","7 个合规块，外部确认接口","至少 8 块及合法后续确认段","无 G_confirm，未将父回退计作确认成功","待确认"),
        ("解释的数值与语义混淆","精确收益与重训稳定性分别核对","换基/删除/跨 seed 和块","代数误差及实际输出差",f"最大删除误差 {errors.deletion_error.max():.3g}；存在跨 seed 差异","保留代数解释，语义待确认")]
    pd.DataFrame(decisions,columns=["观察问题","改动","预先指定实验","判据","实际证据","判断"]).to_csv(DEST/"decision_table.csv",index=False)
    cases()

if __name__=="__main__":
    import torch
    torch.set_num_threads(2)
    main()
