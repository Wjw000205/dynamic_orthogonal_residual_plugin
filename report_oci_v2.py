"""Create the run-cost ledger and the human-readable tables from frozen receipts."""
from pathlib import Path
import pandas as pd

from native_oci_v2 import model_path
from study_oci_v2 import OUT,PLAN,read
from score_oci_v2 import verify
from oci_runtime import Bank


def table(df):
    df=df.copy()
    for col in df.select_dtypes(include="floating"):
        df[col]=df[col].map(lambda x:f"{x:.6f}")
    return "\n".join(["| "+" | ".join(df.columns)+" |","|"+"---|"*len(df.columns)]+
                     ["| "+" | ".join(map(str,row))+" |" for row in df.itertuples(index=False,name=None)])


def main():
    verify("synthetic")
    verify("native")
    ledger=[]
    for domain in ("synthetic","native"):
        real=domain=="native"
        costs=pd.read_csv(OUT/domain/"costs.csv")
        for row in costs.to_dict("records"):
            case,seed,arm=row["case"],row["seed"],row["arm"]
            if arm in ("base","legacy_dynamic_orth","cap1","v05"):
                continue
            folder=OUT/case/str(seed)
            old=Path("reports_oci/diagnosis/runs")/str(seed)
            if real:
                chain=[model_path(case,seed,"initial").with_suffix(".json")]
                if arm=="cross_refine":
                    chain.append(model_path(case,seed,"role_frozen_mlp").with_suffix(".json"))
                if arm!="initial":
                    chain.append(model_path(case,seed,arm).with_suffix(".json"))
            else:
                chain=[old/"role_A/training.json",
                       old/"role_frozen_mlp/training.json" if case=="core" else folder/"base_only.json"]
                if arm!="base_only":
                    chain.append(folder/(arm+".json"))
            receipts=[read(p) for p in chain]
            r=receipts[-1]
            ledger.append(dict(**row,domain=domain,stage_trainable=r["trainable"],stage_frozen=row["model_parameters"]-r["trainable"],
                               grad_tensor_parameters=r.get("parameters_in_tensors_with_observed_nonzero_grad"),
                               prior_seconds=sum(t["seconds"] for t in receipts[:-1]),stage_seconds=r["seconds"],
                               total_seconds=sum(t["seconds"] for t in receipts),prior_steps=sum(t["steps"] for t in receipts[:-1]),
                               stage_steps=r["steps"],total_steps=sum(t["steps"] for t in receipts),
                               selected_epoch=r.get("best_epoch",r.get("epoch")),last_epoch=len(r["curve"])-1,
                               enabled=r.get("enabled",True),lineage=" | ".join(p.as_posix() for p in chain)))
    pd.DataFrame(ledger).to_csv(OUT/"training_costs.csv",index=False)
    syn=pd.read_csv(OUT/"synthetic/summary.csv").pivot(index="case",columns="arm",values="signal").reset_index()
    native=pd.read_csv(OUT/"native/summary.csv")
    base=native.query("arm=='base'").set_index("case").mse
    simple=native.query("arm=='role_frozen_mlp'").set_index("case").mse
    native["base_minus_model"]=native.case.map(base)-native.mse
    native["mlp_minus_model"]=native.case.map(simple)-native.mse
    native.to_csv(OUT/"native/comparisons.csv",index=False)
    routes=[]
    origins=pd.read_csv(OUT/"native/origins.csv.gz").query("arm=='base'")
    for case,sub in origins.groupby("case"):
        bank=Bank.load(OUT/"banks"/(case+".pt"))
        for s,grp in sub.groupby("state"):
            valid=bank.owner[int(s)]
            valid=valid[valid>=0]
            routes.append(dict(case=case,state=int(s),origins=len(grp),K=valid.unique().numel(),rank=len(valid)))
    pd.DataFrame(routes).to_csv(OUT/"native/route_ranks.csv",index=False)
    costs=pd.DataFrame(ledger)
    cost=costs.groupby(["domain","case","arm"])[["prior_steps","stage_steps","stage_trainable","stage_frozen","total_seconds","median_ms","peak_extra_bytes"]].mean().reset_index()
    text=["# 指标与成本表","","## 合成信号系数 MSE","","三个训练和几何 seed 等权。", "",
          table(syn[["case"]+PLAN["arms"]]),"","## 真实开发评价","","差值为同一基模或简单 MLP 减当前系统的观测 MSE，正值表示改善。","",
          table(native[["case","arm","mse","mae","base_minus_model","mlp_minus_model"]]),"",
          "## 预算和推理成本","","seconds 含每项依赖的预热、训练、选择、导出。共享前置训练计入每条路径的独立成本。初始归档的候选与当前机器负载可能不同。median_ms 为已有 B 的 eager 插件路径，包含路由，三次预热、九次同步取中位数；合成批 64、真实批 16。peak_extra_bytes 是相对预热后常驻分配的 CUDA 峰值增量。基模训练时间与插件训练分列，原生 manifest 记录 native_train_seconds。","",table(cost)]
    (OUT/"tables.md").write_text("\n".join(text)+"\n",encoding="utf8")


if __name__=="__main__":
    main()
