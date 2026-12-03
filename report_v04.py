"""Collect paired evidence. Archived and new costs always have separate columns."""
import json
import math
import platform
import subprocess
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from evaluate_v04 import OUT, OLD, METHODS, SEEDS
from native import sha, write
from plugin import Plugin
from settings import fingerprint
from study_v02 import tensor_hash

KEYS=["model","seed","family","method","fixture"]
MODELS=["DLinear","OLinear","PatchTST"]


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def gather(file):
    return [row for m in MODELS for row in read(OUT/"bench"/m/file)]


def paired_science():
    rows=pd.DataFrame(read(OUT/"mechanism_results.json")).query("status=='OK'")
    pairs=[]
    def add(a,b,axis,mode):
        metric=mode+"_mse"
        pairs.append(dict(seed=a.seed,axis=axis,mode=mode,parent=a.decoder+"/"+a.condition,child=b.decoder+"/"+b.condition,
                          parent_mse=a[metric],child_mse=b[metric],mse_reduction=a[metric]-b[metric],
                          net_pp=100*(a[metric]-b[metric])/a.base_mse,signal_error_reduction=a.plugin_signal_error-b.plugin_signal_error if mode=="raw" else None))
    for seed,g in rows.groupby("seed"):
        for _,pair in g.groupby("condition"):
            d=pair.set_index("decoder",drop=False)
            if len(d)==2:
                for mode in (("raw","gated") if d.iloc[0].condition in METHODS else ("raw",)):
                    add(d.loc["scalar"],d.loc["dct"],"decoder",mode)
        for _,p in g.groupby("decoder"):
            p=p.set_index("condition",drop=False)
            for a,b in [("K0","K1_multi"),("K1_multi","K2"),("K2","K3"),("K1_multi","K3"),
                        ("K1_routed_cross","K1_multi"),("K1_global_cross","K1_routed_cross")]:
                for mode in (("raw","gated") if a in METHODS and b in METHODS else ("raw",)):
                    add(p.loc[a],p.loc[b],"frame_or_assignment",mode)
    pd.DataFrame(pairs).to_csv(OUT/"paired_effects.csv",index=False)
    return rows


def costs():
    raw=pd.DataFrame(gather("costs.json"))
    prep=pd.DataFrame(gather("prepare.json"))
    raw.to_csv(OUT/"inference_costs.csv",index=False)
    prep.to_csv(OUT/"prepare_costs.csv",index=False)
    vals=[]
    for key,part in raw.groupby(KEYS):
        identity=dict(zip(KEYS,key))
        sub=prep
        for k,v in identity.items():
            sub=sub[sub[k]==v]
        for path in ("prediction_only","full_aux"):
            tmp=part[part.path==path].pivot(index="round",columns="mode",values="ms")
            assert len(tmp)==5 and tmp.notna().all().all() and len(sub)==5
            a,p=tmp.audit.median(),tmp.prepared.median()
            base=part.query("mode=='base'").ms.median()
            t=sub.ms.median()
            vals.append(dict(**identity,path=path,batch=part.batch.iloc[0],audit_ms=a,prepared_ms=p,saved_ms=a-p,
                             saved_pct=100*(1-p/a),median_round_difference_ms=(tmp.audit-tmp.prepared).median(),
                             audit_min=tmp.audit.min(),audit_max=tmp.audit.max(),prepared_min=tmp.prepared.min(),prepared_max=tmp.prepared.max(),
                             base_ms=base,audit_over_base=a/base,prepared_over_base=p/base,prepare_ms=t,
                             break_even_batches=math.floor(t/(a-p))+1 if a>p else None,
                             prepare_peak_increment_bytes=sub.peak_increment.median(),status="OK"))
    agg=pd.DataFrame(vals)
    agg.to_csv(OUT/"cost_summary.csv",index=False)
    par=gather("parity.json")
    write(OUT/"inference_parity.json",dict(artifacts=par,atol=3e-5,rtol=2e-5,archive_score_atol=5e-6,
        native_verification="v04 cache/checkpoint hashes and first native batch per model; v03 full-origin native/cache parity reused",
        historical_native_sha=sha(OLD/"forward_parity.json")))
    write(OUT/"snapshot_manifest.json",gather("snapshots.json"))
    return agg


def real_pairs(timing):
    records=[]
    historic=pd.read_csv(OLD/"costs.csv").query("scope=='v03_2x2' and path=='prediction_only'")
    effects=pd.read_csv(OLD/"paired_effects.csv").query("effect=='route_single'")
    source=pd.read_csv(OLD/"results.csv")
    timings=timing.query("not fixture and path=='prediction_only'")
    for (model,seed,family),g in source[source.method.isin(["global_single_cross","routed_single_cross"])].groupby(["model","seed","family"]):
        folder=OLD/"real"/model/str(seed)/family
        run=read(folder/"run.json")
        manifest=read(Path("reports")/f"ETTh1_{model}_96"/"cache/manifest.json")
        provenance=read(OLD/"provenance.json")["data"][model]
        assert manifest["checkpoint_hash"]==provenance["checkpoint_hash"]==run["checkpoint_hash"]
        paths=["global_single_cross","routed_single_cross"]
        rank=[]
        for name in paths:
            module=Plugin.load(folder/(name+".pt"),expected=manifest)
            assert tensor_hash(module.experts)==run["candidate_hash"]
            assert module.frame_policy==("global" if name.startswith("global") else "routed")
            rank.append(module.cfg.rank_cap)
        assert rank[0]==rank[1]==run["resolved_config"]["rank_cap"]
        with np.load(folder/"paired_losses.npz",allow_pickle=False) as losses:
            origins=losses["origins"]
            origin=fingerprint(origins.tolist())
            assert origin==run["origin_hash"]["test"]
            for mode,i in (("raw",2),("gated",4)):
                scores=g[g.raw_or_gated==mode].set_index("method")
                a,b=[scores.loc[name] for name in paths]
                for field in ("checkpoint_hash","candidate_hash","cache_hash","base_mse","config_hash","router_id","test_origin_sha"):
                    assert a[field]==b[field]
                delta=float((losses[paths[0]][:,i]-losses[paths[1]][:,i]).mean())
                old=effects.query("model==@model and seed==@seed and family==@family and mode==@mode").iloc[0]
                assert abs(delta-old.mean_mse_reduction)<5e-6 and old.origins==origin
                assert np.allclose([a.mse,b.mse],[losses[n][:,i].mean() for n in paths],atol=5e-6,rtol=0)
                d=dict(model=model,seed=seed,family=family,mode=mode,source="v03_observed_development",
                       checkpoint=a.checkpoint_hash,candidate=a.candidate_hash,origins=origin,n=len(origins),base_mse=a.base_mse,
                       targets=manifest["targets"],scale=manifest["scale"],rank_cap=rank[0],global_mse=a.mse,routed_mse=b.mse,
                       global_improvement_pct=a.relative_improvement,routed_improvement_pct=b.relative_improvement,
                       absolute_mse_gain=delta,dynamic_net_pp=100*delta/a.base_mse,global_gate=a.gate,routed_gate=b.gate,
                       global_ranks=a.ranks,routed_ranks=b.ranks,local_execution=b.local_execution,reason_counts=b.reason_counts,
                       global_local_execution=a.local_execution,global_reason_counts=a.reason_counts)
                ref=source.query("model==@model and seed==@seed and family==@family and method=='direct' and raw_or_gated==@mode")
                d.update(historical_direct_mse=ref.iloc[0].mse,control_network_retrained=False,
                         capacity_matched=family=="legacy")
                for prefix,method in zip(("global","routed"),paths):
                    d[prefix+"_historical_v03_ms"]=historic.query("model==@model and family==@family and seed==@seed and method==@method").iloc[0].ms
                    current=timings.query("model==@model and family==@family and seed==@seed and method==@method")
                    for k in ("audit_ms","prepared_ms"):
                        d[prefix+"_v04_"+k]=None if current.empty else current.iloc[0][k]
                if d["global_v04_prepared_ms"] is not None:
                    d["v04_routing_extra_ms"]=d["routed_v04_prepared_ms"]-d["global_v04_prepared_ms"]
                records.append(d)
    ans=pd.DataFrame(records)
    ans.to_csv(OUT/"real_parent_child_summary.csv",index=False)
    return ans


def manifest():
    import scipy
    import sklearn
    blocked=[row for row in [*read(OUT/"mechanism_results.json"),*gather("parity.json")] if row["status"]!="OK"]
    src=[p for p in Path(".").glob("*.py")]
    archive=read(OUT/"artifact_audit.json")
    for path,record in archive.items():
        assert sha(Path(path))==record["sha256"]
    write(OUT/"v04_manifest.json",dict(reference="1eaa2d3abaf1a0eff585cc25460b6bd195400329",
          protocol_commit="fe8abd0",execution_head=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
          source_sha256={str(p):sha(p) for p in src},scorer="frozen-transfer-v04/1",
          torch=str(torch.__version__),numpy=np.__version__,pandas=pd.__version__,sklearn=sklearn.__version__,scipy=scipy.__version__,
          os=platform.platform(),python=platform.python_version(),gpu=torch.cuda.get_device_name() if torch.cuda.is_available() else None,
          cuda=torch.version.cuda,base_training=0,neural_training=0,optimizer_steps=0,
          v03_reuse={f:sha(OLD/f) for f in ["results.csv","costs.csv","paired_effects.csv","provenance.json","mechanism_results.csv","forward_parity.json"]},
          artifacts="artifact_audit.json",scientific_configs="resolved_configs.json",real_selected_snapshots="snapshot_manifest.json",
          synthetic_selections={str(p):sha(p) for p in (OUT/"synthetic").rglob("K1*.pt")},
          files={p.name:sha(p) for p in OUT.iterdir() if p.is_file() and p.name not in ("v04_manifest.json","science.log") and not p.name.startswith("bench_")},
          status="completed" if not blocked else "partial",blocked=blocked,omissions=["No new independent confirmation interval; all reported test effects are development.",
          "No new Direct training or neural optimization. fixed_dct Direct comparison is historical and unmatched.",
          "fixed_dct seeds 2028/2029 excluded from new real benchmark by protocol."]))


def documents(science, timing, real):
    real_measurements=gather("parity.json")
    complete=(len(science)==36 and len(science.drop_duplicates(["seed","condition","decoder"]))==36
              and len(real_measurements)==24 and all(row["status"]=="OK" for row in real_measurements)
              and len(real)==36)
    if not complete:
        (OUT/"validation_report.md").write_text(
            f"# 部分评估\\n\\n已完成 {len(science)} 个合成条件、{sum(row['status']=='OK' for row in real_measurements)} 个真实推理核验。"
            "逐条件缺项及原因见 mechanism_results.json 与 inference_parity.json。完整矩阵判断尚待核验。\\n",encoding="utf8")
        return
    md=["# v0.4 验证报告", "",
        "在 core/rank4 已观察合成开发集上，DCT 的候选拟合改善转化为完整预测改善。固定候选、分开比较空间后，DCT 全局单 cross 的在三个合法 K1 条件中的平均 MSE 最低。ETTh1 的局部单头在六个模型×家族均值上缓和了误差，只有 DLinear 的 routed 均值同时优于冻结基模。", "",
        "## 制品、样本与评分", "",
        "参考提交 1eaa2d3。全部 12 个合成存档均为与参考 Git blob 一致的真实权重。六个 400 预算输出头严格恢复；同 seed 三套 encoder 参数逐项一致，首个 64 样本开发批次的三种视图 encoder 输出逐元素一致。DCT 2029 的实际轮数为 351，其余五个为 400。这些轮数只描述历史优化。新增训练、优化步及基模重训均为 0。每个 split 的样本和合法 context 指纹见 resolved_configs.json。", "",
        "原 A/B 及候选误差共 12 项复算，最大绝对差约 1.67×10⁻¹⁰。36 个预注册条件全部完成。18 个 K1 均在同一既有 S_select 上独立通过严格均方误差门控。该区间用于过输出头早停。K0/K2/K3 仅报告 raw；开发集标签、真实状态、无噪声均值和真实方向不参与 K1 的推理或门控。", "",
        "## 合成完整预测", "",
        "三个 seed 等权。表中列出 raw MSE 及无噪声完整插件误差；原三头候选均方误差为 scalar 0.174804、DCT 0.087388，基准 MSE 0.266775，观测噪声能量 0.022698。", "",
        "| 条件 | scalar MSE | DCT MSE | 配对 MSE 降幅 | scalar 信号误差 | DCT 信号误差 |","|---|---:|---:|---:|---:|---:|"]
    by=science.groupby(["condition","decoder"])
    for k in ["K0",*METHODS,"K2","K3"]:
        a,b=[by.get_group((k,kind)) for kind in ("scalar","dct")]
        md.append(f"| {k} | {a.raw_mse.mean():.6f} | {b.raw_mse.mean():.6f} | {a.raw_mse.mean()-b.raw_mse.mean():.6f} | {a.plugin_signal_error.mean():.6f} | {b.plugin_signal_error.mean():.6f} |")
    md+=["","每个 seed、每个条件的 DCT 完整 MSE 都低于对应 scalar。旧空间 K0 的平均空间遗漏为 0.10462，两者共享这部分误差。用原 G 重估后，DCT K1_multi 的遗漏降至 0.00021，系数误差为 0.00938；scalar 对应 0.05337 和 0.09417。旧空间能利用一部分候选改善，但它限制了新候选能表达的修正。","","K2 使用真实分组并重新估计组内几何。相对同候选 K1_multi，scalar 平均 MSE 降低 0.00750，DCT 降低约 0.000086。K3 只在 G 上给真实方向分配 head，DCT 平均 MSE 为 0.030073；scalar 为 0.171923，反而弱于其 K2。K3 每状态用四个真实方向；K1 总预算为八。方向、head 指派、有效秩及分组内估计会共同变化，当前比较无法给每项分摊唯一因果份额。K3 的逐状态指派见逐行结果。","","同路由下，多头相对单 cross 的平均 MSE 降低 scalar 0.004380、DCT 0.000064，两个家族各三个 seed 均为正。单头路由相对单头全局，scalar 平均降低 0.001134，DCT 平均增加 0.000116，方向在各自三个 seed 内一致。DCT 全局单头三个 seed 均使用八维，可覆盖生成器两种状态的联合八维空间；这一点限制了动态化可取得的额外收益。DCT 多头相对 DCT 全局单头平均仍高约 0.000052。","","## 真实 ETTh1 的单头父子比较","","每格精度均值覆盖三个插件种子，使用同一基模 checkpoint 与相同开发 origins。净增量分母为共同 base MSE。时间列为同制品对的当期 prepared 端到端差，再在已计时种子中取均值；legacy 三个 seed、fixed_dct 仅 2027。", "",
         "| 基模 | 候选 | global 对 base (%) | routed 对 base (%) | routed 降低的 MSE | 动态净增量 (百分点) | 增加 ms/批 |","|---|---|---:|---:|---:|---:|---:|"]
    real_g=real[real["mode"]=="gated"]
    for (model,family),g in real_g.groupby(["model","family"]):
        md.append(f"| {model} | {family} | {g.global_improvement_pct.mean():+.4f} | {g.routed_improvement_pct.mean():+.4f} | {g.absolute_mse_gain.mean():+.6f} | {g.dynamic_net_pp.mean():+.4f} | {g.v04_routing_extra_ms.mean():+.3f} |")
    md+=["","18 对中有 16 对的 gated MSE 低于相同候选的全局单头。三种基模各有一套冻结权重，比较共用底层时段。v03 的同路由多头仅在 18 对中的 1 对优于 routed single，六个家族×模型的平均增量均为负。合成上的多头增量未在这些真实任务上建立必要性。Direct 沿用历史结果，fixed_dct 的对照未重新匹配容量或重训。","","## 快照正确性与成本",""]
    par=gather("parity.json")
    max_score=max(row["reference_max_error"] for row in par)
    max_cont=max(v for row in par for k,v in row["max_field_errors"].items() if k not in ("fast_vs_aux","attribution"))
    md.append(f"24 个已选择制品全部通过全 origin 核验。每制品 DLinear/OLinear 各 2785 个 origin，PatchTST 按原生尾批保留 2688 个。完整 aux 的连续字段最大 audit/prepared 绝对差 {max_cont:.2g}，全部离散字段一致。与 v03 评分的最大绝对差 {max_score:.2g}。18 项 CPU 回归包含绑定失效、源对象隔离、导出副本、父模块递归修改、重复哈希计数及 OFF/零秩/OOD/低支持 fixture。")
    md+=["","下表按单制品先配对，再对 24 个自然制品取中位数。单列的中位数与逐制品差值的中位数可以不同。","",
         "| 输出 | audit ms | prepared ms | 配对节省 ms | 配对节省比例 | 节省范围 ms | 首个摊销批数范围 |","|---|---:|---:|---:|---:|---:|---:|"]
    for path,g in timing[~timing.fixture].groupby("path"):
        md.append(f"| {path} | {g.audit_ms.median():.3f} | {g.prepared_ms.median():.3f} | {g.saved_ms.median():.3f} | {g.saved_pct.median():.1f}% | {g.saved_ms.min():.3f}–{g.saved_ms.max():.3f} | {g.break_even_batches.min():.0f}–{g.break_even_batches.max():.0f} |")
    g=timing.query("not fixture and path=='prediction_only'")
    f=timing.query("fixture and path=='prediction_only'").iloc[0]
    comp=pd.read_csv(OUT/"inference_costs.csv").query("not fixture and mode=='component'").groupby("path").ms.median()
    md.append(f"\n每制品的一次准备时间中位数为 {g.prepare_ms.median():.3f} ms，范围 {g.prepare_ms.min():.3f}–{g.prepare_ms.max():.3f} ms。准备额外峰值显存为 {g.prepare_peak_increment_bytes.min()/1024:.1f}–{g.prepare_peak_increment_bytes.max()/1024:.1f} KiB。GPU 为 RTX 4070 Ti SUPER，batch 为 DLinear 32、OLinear 16、PatchTST 128。两个模式独立驻留并各自重置峰值；准备时的源对象和副本同时驻留计入准备增量。")
    md.append(f"\n诊断微计时中位数为校验 {comp.audit_validation:.3f} ms、全部候选 {comp.all_candidates:.3f} ms、路由 {comp.router:.3f} ms、投影乘法 {comp.project_all:.3f} ms。prediction-only 可裁剪无用 head，部分诊断复用中间量，分项不能直接相加来解释总耗时。OFF fixture 实际调用 base+plugin 的 audit/prepared 为 {f.audit_ms:.3f}/{f.prepared_ms:.3f} ms。单机延时受系统调度影响。")
    checks=read(OUT/"decomposition_checks.json")
    md+=["","## 数学核验与研究决策","",
         "对每个实际执行的正交 frame，完整窗口平方损失的改善等于收益算子的投影迹，等于各分支有符号收益之和。固定输出删除某分支的 MSE 增量等于其有符号收益。原始候选能量与有符号收益分别解释。信号误差分解成空间遗漏和系数误差。实际 MSE 还包含噪声能量和直接计算的有限样本交叉项 2〈R−μ, μ−δ〉/(HC)。OFF 的实际 projector 和系数为零。所有公式都用相同目标坐标及 HC 归一。", "",
         "36 个条件的最大误差为 "+", ".join(f"{k} {max(v[k] for v in checks):.3g}" for k in ("orthogonality","trace","attribution","deletion","signal","noise"))+"。这些是数值与代数核验，未建立 head 的统计独立性、因果解释或对未来分布的风险保证。","",
         "**下一轮只保留强全局单 cross 与同候选 routed single 的父子比较。** 在用途清楚的未观察区间锁定权重、样本、门控和成本预算，检验净增量能否复现。暂停追加 DCT 训练、增加 head/原型、扩大任务矩阵。保留多头作为机制对照。当前没有合法独立确认结果。","","完整逐 seed 评分、误差分解、执行秩、支持和回退见 mechanism_results.json；真实逐对数值与时延来源见 real_parent_child_summary.csv。运行命令及未运行项见 reproduce.md。"]
    (OUT/"validation_report.md").write_text("\n".join(md)+"\n",encoding="utf8")
    pd.DataFrame([
        ("候选改善能否转化","同 seed 同条件 scalar→DCT","36 格完整 MSE；K1_multi 0.169597→0.032210","支持此合成开发机制","停止追加优化步"),
        ("旧空间兼容性","K0→K1_multi","DCT 0.140390→0.032210；同一学习路由","重估改善，旧空间明显遗漏","保留针对新候选重估几何"),
        ("分组与分工","K1_multi→K2→K3","DCT 0.032210→0.032124→0.030073；scalar K3 弱于 K2","仅部分定位","不单独归因于路由准确率"),
        ("多头必要性","同路由单头→多头","DCT 合成平均下降 0.000064；历史真实仅 1/18 改善","未建立真实必要性","保留强单头父空间"),
        ("动态单头必要性","global→routed","合成 DCT 三个 seed 反向；ETTh1 六家族均值正、16/18 对正","待独立确认","固定父子比较、核算延时"),
        ("快照效率","同制品同 batch 配对","24 个制品全 origin 等价；原始时间见 inference_costs.csv","支持限定运行契约","按部署批数核算摊销")
    ],columns=["问题","预定比较","实际证据","判断","下一步"]).to_csv(OUT/"decision_table.csv",index=False)


if __name__=="__main__":
    science=paired_science()
    timing=costs()
    real=real_pairs(timing)
    documents(science,timing,real)
    manifest()
