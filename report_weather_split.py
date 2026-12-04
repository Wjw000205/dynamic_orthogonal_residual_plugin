"""Render rolling Weather tables from the scored CSVs and locked training receipts."""
import argparse
import json
from pathlib import Path

import pandas as pd


ARMS = ["radial","tangent","joint","mlp_matched"]


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def markdown(df):
    cols=df.copy()
    for name in cols.select_dtypes(include="floating"):
        cols[name]=cols[name].map(lambda x: f"{x:.6f}" if pd.notna(x) else "—")
    return "\n".join(["| "+" | ".join(cols.columns)+" |","|"+"---|"*len(cols.columns)]
                     +["| "+" | ".join(map(str,row))+" |" for row in cols.itertuples(index=False,name=None)])


def training_ledger(root):
    plan=read_json(root/"protocol.json")
    lock=read_json(root/"training_lock.json")["files"]
    rows=[]
    for name in lock:
        path=Path(name)
        if path.name!="training.json":
            continue
        r=read_json(path)
        rows.append(dict(fold=r["fold"],seed=r["seed"],arm=r["arm"],trainable=r["trainable"],
                         frozen=r["parameters"]-r["trainable"],total=r["parameters"],steps=r["steps"],
                         seconds=r["seconds"],chosen_epoch=r["epoch"],cap=len(r["trace"])-1,
                         selection_candidates=len(r["trace"])))
    frame=pd.DataFrame(rows).sort_values(["fold","seed","arm"])
    assert set(frame.arm)==set(plan["arms"]) and not frame.duplicated(["fold","seed","arm"]).any()
    frame.to_csv(root/"training_summary.csv",index=False)
    return frame


def per_seed_table(df):
    keys=["seed","arm","mse","mae"]
    out=df[keys].copy()
    for key,label in [("anchor","锚点"),("base","DLinear"),("mlp","MLP")]:
        out[label+"−模型 MSE"]=df[key+"_mse_gain"]
        out["胜"+label+"折数"]=df[key+"_positive_folds"].astype(int)
    return out.sort_values(["seed","arm"])


def main(root):
    info=read_json(root/"evaluation_receipt.json")
    selected=pd.read_csv(root/"selected/by_seed.csv")
    folds=pd.read_csv(root/"selected/by_seed_fold.csv")
    last=pd.read_csv(root/"last/by_seed.csv")
    ledger=training_ledger(root)
    references=selected[selected.arm=="joint"][["seed","base_mse","base_mae","anchor_mse","anchor_mae"]]
    monthly=folds.pivot(index=["fold","seed"],columns="arm",values="anchor_mse_gain")[ARMS]
    refs=folds[folds.arm=="joint"].set_index(["fold","seed"])[["n_origins","base_mse","anchor_mse"]]
    monthly=refs.join(monthly).reset_index()
    duo=selected.merge(last,on=["seed","arm"],suffixes=("_selected","_last"),validate="one_to_one")
    dual=duo[["seed","arm","mse_selected","mae_selected","anchor_mse_gain_selected","anchor_positive_folds_selected",
              "mse_last","mae_last","anchor_mse_gain_last","anchor_positive_folds_last"]]
    ledger["picked_zero"]=(ledger.chosen_epoch==0).astype(int)
    ledger["picked_cap"]=(ledger.chosen_epoch==ledger.cap).astype(int)
    cost=ledger.groupby("arm").agg(fits=("seed","size"),trainable=("trainable","first"),
        frozen=("frozen","first"),total=("total","first"),steps_per_fit=("steps","first"),
        candidates=("selection_candidates","first"),cap=("cap","first"),selected_epoch0=("picked_zero","sum"),
        selected_cap=("picked_cap","sum"),total_fit_s=("seconds","sum"),mean_fit_s=("seconds","mean")).reset_index()
    assert (ledger.groupby("arm")[["trainable","frozen","total","steps","cap","selection_candidates"]].nunique()==1).all().all()
    ci=pd.read_csv(root/"selected/paired.csv")
    ci=ci[(ci.fold=="all")&(ci.metric=="mse")&(ci.arm!="mlp_matched")]
    ci=ci[["arm","reference","reference_minus_arm","lower","upper","n_origins","covered_origins",
           "covered_mean","covered_lower","covered_upper"]]
    components=folds[folds.arm=="joint"][["fold","seed","energy","inner","radial_gain","tangent_gain","anchor_mse_gain"]]
    month=folds.fold.nunique()
    text=[
        "# 分支滚动评价数表",
        f"每种权重策略包含 {month} 个前推月折、{info['n_origins']:,} 个不同 origin。平均损失按实际预测 origin 加权；胜出折数给每个自然月一票。所有收益均为参照 MSE 减模型 MSE，按未四舍五入的数值严格大于零计胜。锚点是相同 seed 的冻结角色编码器加初始头，基模是原生冻结 DLinear。",
        "## 冻结参照",markdown(references),
        "## 按选择集挑选权重：逐 seed",
        f"每个 seed 每种读出满分为 {month} 折。MLP 与自身的差值为零。",markdown(per_seed_table(selected)),
        "## 各月各 seed 的方向增益",
        "radial、tangent、joint、mlp_matched 四列分别是相应读出相对同一锚点的 MSE 改善；另外两列给出未修正基模和锚点的风险。每行所有读出共用完全相同的 origin。",
        markdown(monthly),
        "## 各月联合模型的实际修正分量",
        "energy 为实际系数增量的平方范数，inner 为它与锚点剩余误差的内积，两者按 HC 归一。joint 的径向、切向后验收益之和与 anchor_mse_gain 在数值精度内一致。",markdown(components),
        "## 同一轨迹的固定末轮检查",
        "selected 按先前选择段取证，last 固定取训练的第 6 轮。二者使用同一批未来 origin，均未使用额外 gate。",markdown(dual),
        "## 配对不确定性",
        "先对同一 origin 平均三个固定训练种子的损失差，再按月份和时间连续段独立进行 H=96 移动块重采样。lower/upper 为全期条件 95% 区间；出现不足两个完整块的连续段时，全期点估计仍包含该段，区间另在 covered_origins 覆盖的子集列出。该区间只描述给定模型、给定月份内的配对误差，不包含训练随机性或对未来月份的抽样不确定性。",markdown(ci),
        "## 拟合成本",
        "每一项从对应 seed 的同一归档编码器与初始头出发，两者在本轮冻结。fit_s 从新读出的训练循环开始，含逐 epoch 验证和权重导出；冻结特征预计算、原始锚点预热、数据处理和后续评分未算入该列。total_fit_s 为各 seed 和折的记录耗时之和。训练预算共用；径向和联合都需要执行两层消息以生成径向头读取的最终描述。切向移除径向标量头和最终描述计算。",
        markdown(cost),"[逐次训练成本与选中轮次](training_summary.csv) · [逐折逐种子完整得分](selected/by_seed_fold.csv) · [选中模型配对区间](selected/paired.csv) · [固定第 6 轮配对区间](last/paired.csv)"]
    (root/"tables.md").write_text("\n\n".join(text)+"\n",encoding="utf-8")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=Path("reports_weather_split"))
    main(parser.parse_args().root)
