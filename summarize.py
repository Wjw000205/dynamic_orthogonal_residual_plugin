"""Build lossless task tables and a Chinese validation report from recorded files."""
import json
import platform
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from cache import split_audit
from native import RECIPES,PROTOCOL,write

R=Path("reports")


def read(p):
    return json.loads(p.read_text(encoding="utf8"))


def markdown(df):
    cols=list(df.columns)
    return "\n".join(["| "+" | ".join(cols)+" |","|"+"---|"*len(cols)]+[
        "| "+" | ".join("—" if pd.isna(v) else f"{v:.5f}" if isinstance(v,float) else str(v) for v in row)+" |"
        for row in df.itertuples(index=False,name=None)])


def records(frame):
    return json.loads(frame.to_json(orient="records",double_precision=15))


def main():
    rows=[]
    catalogs={name:{} for name in ["provenance","split_audit","geometry_diagnostics","explanation_diagnostics","resolved_configs"]}
    costs=[]
    for folder in sorted(R.iterdir()):
        if not folder.name.startswith("ETTh1_") or not (folder/"provenance.json").is_file():
            continue
        prov=read(folder/"provenance.json")
        catalogs["provenance"][folder.name]=prov
        catalogs["resolved_configs"][folder.name]=read(folder/"resolved_configs/native.json")
        if (folder/"split_audit.json").exists():
            catalogs["split_audit"][folder.name]=read(folder/"split_audit.json")
        for path in sorted(folder.glob("seed_*/results.json")):
            key=folder.name+"/"+path.parent.name
            table=read(path)
            if table[0]["status"]!="OK":
                rows+=table
                continue
            for item in ["geometry_diagnostics","explanation_diagnostics"]:
                f=path.with_name(item+".json")
                if f.exists():
                    catalogs[item][key]=str(f.relative_to(R))
            catalogs["resolved_configs"][key]=read(path.parent/"resolved_configs/plugin.json")
            bench_path=path.with_name("native_parity.json")
            bench=read(bench_path) if bench_path.exists() else {}
            training=read(path.with_name("training.json"))
            costs.append(dict(task=key,native_seconds=prov["native_train_seconds"],**{k:v for k,v in training.items() if k not in ("selection_trace","direct_trace","gates")},**bench))
            rows+=table
    # Inspect actual official recipes and the shared native ETTh1 boundaries before any H=720 fit.
    from native import recipe,ROOT
    for model,(sub,script) in RECIPES.items():
        argv=recipe(ROOT/"vendor"/model/sub/script,720)
        audit=split_audit(8640,11520,14400,720)
        assert not audit["geom"]["passed"] and not audit["select"]["passed"]
        task=f"ETTh1_{model}_720"
        catalogs["split_audit"][task]=audit
        source=catalogs["provenance"].get("ETTh1_"+model+"_96",{})
        rows.append(dict(dataset="ETTh1",backbone=model,L=int(argv[argv.index("--seq_len")+1]),H=720,C_out=7,
                   backbone_commit=source.get("backbone_commit"),plugin_variant="dynamic_orth",plugin_seed=2027,
                   protocol=PROTOCOL,**{"n_"+k:v["windows"] for k,v in audit.items()},
                   status="BLOCKED_INSUFFICIENT_CALIBRATION",
                   failure_reason="G_geom and S_select each have only one legal target window."))
    for model in RECIPES:
        for ds in ["ETTh1"]:
            if not any(r["dataset"]==ds and r["backbone"]==model and r["H"]==96 for r in rows):
                profile=R/f"{ds}_{model}_96"/"memory_preflight.json"
                reason="尚无已完成的匹配训练、缓存与插件结果"
                if profile.exists():
                    size=read(profile)["saved_storages_bytes"]/2**30
                    reason+=f"；原生前向训练需为反向保存 {size:.2f} GiB 张量，另需梯度和工作区"
                rows.append(dict(dataset=ds,backbone=model,H=96,plugin_variant="dynamic_orth",plugin_seed=2027,
                                 protocol=PROTOCOL,status="NOT_EVALUATED",failure_reason=reason))
    df=pd.DataFrame(rows)
    df.to_csv(R/"results.csv",index=False)
    write(R/"results.json",records(df))
    for k,v in catalogs.items():
        write(R/(k+".json"),v)
    valid=df[df.status=="OK"]
    stats=valid.groupby(["dataset","backbone","H","plugin_variant","raw_or_gated"]).agg(
      seeds=("plugin_seed","count"),mse_mean=("plugin_mse","mean"),mse_sample_sd=("plugin_mse","std"),
      improvement_mean=("delta_mse_pct","mean"),improvement_sample_sd=("delta_mse_pct","std")).reset_index()
    stats.to_csv(R/"seed_summary.csv",index=False)
    pd.DataFrame(costs).to_csv(R/"costs.csv",index=False)
    sel=valid[(valid.raw_or_gated=="gated")&(valid.plugin_variant=="dynamic_orth")]
    focus=sel[["dataset","backbone","H","plugin_seed","n_test","base_mse","plugin_mse","delta_mse_pct","base_mae","plugin_mae","fallback_rate"]]
    primary=valid[(valid.raw_or_gated=="raw")&(valid.plugin_seed==2027)&(valid.H==96)]
    comparison=primary.pivot(index=["dataset","backbone"],columns="plugin_variant",values="delta_mse_pct").reset_index()
    comparison=comparison[["dataset","backbone","direct_residual","candidate_ensemble","contextual_ensemble","global_orth","dynamic_orth","shuffled_context","expert_assignment_swap"]]
    lines=["# 动态正交残差插件验证报告","","## 部署规则下的逐任务结果","",
        "相对改善为 100 ×（基模 MSE − 修正 MSE）/ 基模 MSE。负数表示退化。每一行独立拟合插件，同一任务内所有几何对照共享候选与 checkpoint。","",
        markdown(focus),"","## 原始修正与对照","",
        "表中为 seed 2027、H=96 的测试 MSE 相对改善百分比，包含在选择段没有通过部署开关的原始输出。各变体的开关状态和部署结果在 results.csv。","",
        markdown(comparison),"","## 假设与误差诊断","",
        "ETTh1 的 DLinear 和 PatchTST 在三个种子的测试窗口全部回退到全局几何，因此动态空间与全局空间表现相同。DLinear 在三个种子中两次改善、一次退化。PatchTST 和 OLinear 在三个种子的部署规则下均退化。OLinear 的动态空间相对全局空间缓和了部分误差，但单靠这一比较无法支持跨基模有效性。开关在 S_select 通过仍可能在测试退化。","",
        "普通集成和单候选的逐任务对照见完整表。结合 ETTh1 的回退率、单候选与分支互换结果，目前无法证明三种视图稳定互补。Weather 和 Electricity 已依用户要求结束扩展，原有记录保存在各自目录，本报告只统计 ETTh1。","",
        "固定预测器合成机制与完整神经插件分别记录在 synthetic.json 和 synthetic_end_to_end.json。前者的理想可预测视图能在状态空间变化时受益，后者在真秩 1 时仍可分配额外方向，在真秩 4 时可能漏掉方向。无信号时数值求解允许零秩，但有限样本的收益估计和部署开关仍可选到伪方向。","",
        "H4 在指定平方度量下通过了重构、固定输出删除、组内旋转和算子恒等检查。H5 的代数换基不变性与拟合稳定性应分开解读。各原型的跨种子投影距离、时间覆盖差异、路由变化及扰动幅度记录在 stability.json 和 explanation_diagnostics.json。尚无独立重复任务证明数据驱动的分量具有稳定语义。","",
        "下一轮建议只更改局部几何估计的支持量设计：在新任务预先指定更长的独立几何校准段，固定候选、正则项与秩预算，再比较动态和全局空间。先检查有多少测试窗口真正走到受支持的局部空间。避免在本轮 test 上回选方案。","",
        "## 标签预算、成本与边界","",
        "P_fit 和 G_geom 提供候选与几何所需的额外标签，S_select 既选候选 epoch 又选部署开关。官方 val 已用于基模 early stopping。split_audit.json 保存区间、窗口与非重叠块数。未构造统计置信区间。不同官方 recipe 的绝对排名不构成统一超参数比较。","",
        "costs.csv 列出实测训练时间、权重与几何存储、GPU 峰值、同 batch 原生和包装后延时、卷积/线性/投影的乘加 FLOPs。部分计时存在同机 GPU 作业竞争。DLinear ETTh1 H=96 的 seed 2027 在保存计时收据前遇到序列化读取失败，已恢复原 checkpoint，候选和直接对照训练时间留空。","",
        "完整逐单元指标在 results.csv 与 results.json，跨种子均值和样本标准差在 seed_summary.csv。单种子任务的标准差留空。raw/gated 分开，投影/归因误差只对适用的方法报告。H=720 的 ETTh1 几何和选择段各只有一个合法窗口，已标记 BLOCKED。","",
        "## 实验记录","","README.md 给出安装、三仓 SHA、shell 参数展开、训练兼容改动与复现命令。现有工程测试原始输出在 tests.log。每个任务均有独立原生配置、缓存哈希、几何诊断、逐 origin 收益与案例曲线。图中展示的案例由最小、中位、最大原始收益规则决定。"]
    (R/"validation_report.md").write_text("\n".join(lines)+"\n",encoding="utf8")
if __name__=="__main__":
    main()
