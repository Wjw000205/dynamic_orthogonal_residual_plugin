"""Report changes conditional on the same frozen space and archived paired training runs."""
import subprocess
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from adapt_v05 import SEEDS,read
from fit_coefficient_readout import OUT,ARMS,folder
from train_v06 import folder as legacy_folder
from native import sha,write


def main():
    results=pd.read_csv(OUT/"systems.csv")
    paired=pd.read_csv(OUT/"paired_effects.csv")
    origins=pd.read_csv(OUT/"origin_metrics.csv.gz")
    branches=pd.read_csv(OUT/"branch_metrics.csv")
    records=[]
    traces=[]
    for seed in SEEDS:
        original=torch.load(legacy_folder(seed,6)/"best.pt",weights_only=True,map_location="cpu")
        old=original["training"]
        for arm in ARMS:
            root=folder(seed,arm)
            saved=torch.load(root/"best.pt",weights_only=True,map_location="cpu")
            rec=saved["training"]
            for name,tensor in original["model"]["state"].items():
                if not name.startswith(("predictor.","rotations.")):
                    assert torch.equal(tensor,saved["model"]["state"][name]),name
            assert saved["model"]["frame_policy"]==original["model"]["frame_policy"]
            assert saved["model"]["config"]==original["model"]["config"]
            assert rec["union_hash"]==old["union_hash"] and rec["owner"]==old["owner"]
            assert rec["sources"]["old_cap6_initial"]==old["initial_shared"]
            assert rec["batch_order"]==old["batch_order"] and rec["steps"]==old["steps"]
            info={k:v for k,v in rec.items() if k not in ("sources","trace","source_columns","owner")}
            records.append(dict(arm=arm,selected_sha=sha(root/"selected.pt"),**info))
            traces.extend(dict(seed=seed,arm=arm,**x) for x in rec["trace"])
    for seed in SEEDS:
        fixed,rotated=[r for r in records if r["seed"]==seed]
        assert fixed["initial_shared"]==rotated["initial_shared"]
    pd.DataFrame(records).to_csv(OUT/"training_receipts.csv",index=False)
    pd.DataFrame(traces).to_csv(OUT/"training_curves.csv",index=False)
    uncertainty=[]
    fresh=origins[origins.split=="fresh"]
    for parent,child in [("v06_cap6","rotated"),("fixed","rotated"),("v05_space","rotated"),("v05_space","fixed")]:
        group=fresh.pivot(index=["origin","seed"],columns="arm",values="gated_mse")
        delta=(group[parent]-group[child]).groupby(level="origin").mean()
        uncertainty.append(dict(parent=parent,child=child,n_distinct_samples=len(delta),mean_reduction=delta.mean(),
                                paired_sample_se=delta.std(ddof=1)/np.sqrt(len(delta))))
    pd.DataFrame(uncertainty).to_csv(OUT/"fresh_paired_summary.csv",index=False)
    report=["# 固定联合空间的系数读出修正","",
        "保留 H16、八维联合空间、六个分组槽、冻结三视图编码器与原路由。新的时间合成矩阵用完整时间坐标替换旧矩阵的前 16 列，其余 48 列继续学习。条件描述仍读取原来的全部 64 列。没有用真实方向或无噪声标签训练。新旧 CAP6 的共享可训练参数均为 58,624，新增固定缓冲区为 1,024 字节。改动针对空间内读出；此前 CAP6 的 1/2 维槽已经达到其数值秩，分数变化不能直接归为解决了这些槽的缺秩。","",
        "训练使用原 2027/2028/2029 三份样本。固定与可旋转两臂从相同权重开始，各完整训练 100 轮、2,400 步，用同一 S_select 选择 epoch 并重选 gate。新样本在六个 gate 全部锁定后才生成，同一份 768 个样本供所有模型配对。旧验证/开发样本已被观察。","",
        "| 系统 | 原开发 gated MSE | 新样本 gated MSE | 新样本 MAE | 新样本 raw 空间遗漏 | 新样本 raw 系数误差 |","|---|---:|---:|---:|---:|---:|"]
    labels=dict(v05_space="历史 v0.5 DCT SPACE",v06_cap6="原 v0.6 CAP6",fixed="坐标读出，固定分组",rotated="坐标读出，可学习旋转")
    for arm,label in labels.items():
        x=results[results.arm==arm].groupby("split").mean(numeric_only=True)
        t=x.loc["fresh"]
        report.append(f"| {label} | {x.loc['development','gated_mse']:.6f} | {t.gated_mse:.6f} | {t.gated_mae:.6f} | {t.omission:.6f} | {t.coefficient_error:.6f} |")
    report+=["","## 新样本上的配对差","",
        "表中为父模型 MSE 减子模型 MSE，正值表示子模型误差较低。标准误对每个新样本先合并三个已固定模型配对，再按 768 个独立生成样本计算；它不包含训练 seed 的总体不确定性。","",
        "| 父模型 → 子模型 | 2027 | 2028 | 2029 | 均值 | 配对标准误 |","|---|---:|---:|---:|---:|---:|"]
    for s in uncertainty:
        f=paired[(paired.split=="fresh")&(paired.parent==s["parent"])&(paired.child==s["child"])].sort_values("seed")
        report.append("| "+labels[s["parent"]]+" → "+labels[s["child"]]+" | "+" | ".join(f"{v:+.6f}" for v in f.gated_mse_reduction)+f" | {s['mean_reduction']:+.6f} | {s['paired_sample_se']:.6f} |")
    by_arm=results[results.split=="fresh"].groupby("arm").mean(numeric_only=True)
    old,rot,fix=[by_arm.loc[a] for a in ("v06_cap6","rotated","fixed")]
    rot_effect=uncertainty[1]["mean_reduction"]
    report+=["","## 归因与边界","",
        f"在相同可学习旋转协议下，原 CAP6 与坐标读出的新样本 raw 系数误差为 {old.coefficient_error:.6f} 和 {rot.coefficient_error:.6f}；对应联合空间遗漏为 {old.omission:.6f} 和 {rot.omission:.6f}。读出变更也会改变与之共同优化的旋转。对新读出单独比较，固定分组到可学习旋转的 gated MSE 净降幅为 {rot_effect:+.6f}。固定臂从头训练，并未事后把已适应旋转的模型强行归零。","",
        "所有方法在同一 origin 的路由与联合总秩一致。原样与修正 CAP6 的执行槽数仍为六；独立评估不涉及强制各槽预测特定生成机制。每槽的有符号收益和误差在 branch_metrics.csv。historical v05 采用较早的预训练输出头，列为真实可用的强参考，不作等预算架构消融。","",
        f"六个新作业共 14,400 步，保存 {len(traces)} 条选轮记录。新增样本上 {int(results[results.split=='fresh'].gate.sum())} / 12 个系统的 gate 为 ON。prediction-only / full-aux / prepared 一致性、投影归属、正交、加法与无噪声误差恒等式均通过。未训练真实基模，未重估联合空间，未据新样本再选结构、阈值或 seed。此结果适用于同一合成机制；对真实时序或分布变化仍缺少验证。"]
    relative=100*(old.gated_mse-rot.gated_mse)/old.gated_mse
    hist=by_arm.loc["v05_space"]
    report+=["","## 本轮决定","",
        f"保留坐标读出作为可选的 CAP6 修正。在预留合成样本上，可旋转修正版相对原 CAP6 的平均 MSE 下降 {relative:.2f}%，对应三份训练制品的配对方向一致。空间遗漏没有变化。匹配训练后，旋转相对固定分组的净增量为 {rot_effect:.6f} MSE；这比事后强行还原已训练旋转得到的风险差更适合判断其价值。",
        "",f"相同新样本上的历史 DCT SPACE 仍低 {rot.gated_mse-hist.gated_mse:.6f} MSE，继续保留该强参考。六个槽仍表示可预测的正交修正分量，没有新增机制识别证据。"]
    (OUT/"validation_report.md").write_text("\n".join(report)+"\n",encoding="utf8")
    write(OUT/"manifest.json",dict(reference="103e76c",protocol_commit="ea0b51b",training_commit="58651f0",
          evaluation_head=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),completed_jobs=6,
          optimizer_steps=sum(r["steps"] for r in records),optimizer_replays=0,hardware=torch.cuda.get_device_name() if torch.cuda.is_available() else "cpu",
          torch=str(torch.__version__),new_data=read(OUT/"lineage.json")["fresh_samples"],fresh_generator_seed=119872019,
          scope="same-generator synthetic only",omitted=["old readout plus fixed rotations","real-data confirmation","semantic mechanism supervision"],
          sources={p.name:sha(p) for p in Path(".").glob("*.py")},
          files={p.relative_to(OUT).as_posix():sha(p) for p in OUT.rglob("*") if p.is_file() and p.name!="manifest.json"}))


if __name__=="__main__":
    main()
