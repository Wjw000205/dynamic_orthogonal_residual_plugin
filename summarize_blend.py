"""Matched, origin-level evaluation of continuous feedback and expert screening.

All models share forecast origins within task. The four-arm decomposition uses
loss contrasts on that same panel, with no post-hoc choice of checkpoints.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from blend_data import ROOT, PREVIOUS, TASKS, SEEDS
from native import sha, write
from oci_study import read
from summarize_adaptive import paired_intervals, seed_effects
from train_gain import verify

KEY = ["fold","seed","origin","arm"]
LOSS = ["mse","mae"]
NEW = ["base","adaptive","blend_only","match_only","blend","fixed","fixed_blend",
       "always","static","constant","ridge_blend","band_blend","unscreened"]
OLD = ["online","online_ridge","online_fixed_matched","online_fixed_ridge",
       "free","cal_ridge","ridge_constant"]
ARMS = NEW + OLD
PAIRS = [("blend",a) for a in ARMS if a!="blend"]
PAIRS += [(a,"base") for a in ARMS if a not in ("base","blend")]
PAIRS += [("blend_only","adaptive"), ("match_only","adaptive"), ("fixed_blend","fixed"),
          ("fixed_blend","online_fixed_matched"), ("ridge_blend","online_ridge")]
CONTRASTS = [(a,b,m) for a,b in PAIRS for m in LOSS]
LEVELS = [("summary",[]),("by_seed",["seed"]),("by_fold",["fold"]),("by_fold_seed",["fold","seed"])]


def checked(path, known):
    if path.as_posix() not in known:
        raise ValueError(f"Unbound artifact {path}")
    return pd.read_csv(path,usecols=KEY+LOSS)


def validate(df, fold, expected, arms):
    if (set(df.fold)!={fold} or set(df.seed)!=set(SEEDS) or set(df.arm)!=set(arms)
            or len(df)!=len(expected)*len(SEEDS)*len(arms) or df.duplicated(KEY).any()
            or df[KEY].isna().any().any() or not pd.api.types.is_integer_dtype(df.origin)
            or not np.isfinite(df[LOSS]).all().all() or df[LOSS].min().min()<0):
        raise ValueError(f"Incomplete or invalid paired panel in {fold}")
    np.testing.assert_array_equal(np.sort(df.origin.unique()),expected)


def load(task):
    root, archive = ROOT/task, PREVIOUS/task
    locks = [root/"training_lock.json",root/"evaluation.json",root/"controls.json",root/"policy_lock.json",
             archive/"evaluation.json",archive/"controls.json"]
    receipts={p:verify(p) for p in locks}
    training=receipts[root/"training_lock.json"]
    evaluation=receipts[root/"evaluation.json"]
    policy=receipts[root/"policy_lock.json"]
    if (training["task"]!=task or training["seeds"]!=list(SEEDS) or training["folds"]!=policy["folds"]
            or evaluation["policy_lock"]!=sha(root/"policy_lock.json")
            or evaluation["source"]!=sha("score_blend.py")):
        raise ValueError("Forecast panel is not bound to the expected task, calendar and policy")
    files={p.as_posix():sha(p) for p in locks}
    known={Path(k).as_posix() for r in receipts.values() for k in r["files"]}
    parts,parity=[],[]
    worst=0.
    for fold in training["folds"]:
        w=root/fold/"windows.json"
        expected=read(w)["evaluation"]
        if w.as_posix() not in known or not expected or expected!=read(archive/fold/"windows.json")["evaluation"]:
            raise ValueError("Unbound or changed origin schedule")
        new=checked(root/fold/"origins.csv.gz",known)
        controls=checked(root/fold/"controls.csv.gz",known)
        validate(new,fold,expected,NEW)
        validate(controls,fold,expected,["base",*OLD])
        joined=pd.concat([new,controls[controls.arm!="base"]],ignore_index=True)
        validate(joined,fold,expected,ARMS)
        old=checked(archive/fold/"origins.csv.gz",known)
        historical=pd.concat([old[old.arm.isin(["adaptive","fixed"])],
                              checked(archive/fold/"controls.csv.gz",known)],ignore_index=True)
        retain=["adaptive","fixed","base",*OLD]
        validate(historical,fold,expected,retain)
        a,b=[p.set_index(KEY)[LOSS].sort_index() for p in
             (historical,joined[joined.arm.isin(retain)])]
        pd.testing.assert_index_equal(a.index,b.index)
        base=b.xs("base",level="arm")
        for other in (a.xs("base",level="arm"),controls.set_index(KEY)[LOSS].sort_index().xs("base",level="arm")):
            pd.testing.assert_index_equal(base.index,other.index)
            np.testing.assert_allclose(base,other,atol=1e-9,rtol=1e-7)
            worst=max(worst,float((base-other).abs().max().max()))
        for arm,diff in (b-a).groupby(level="arm"):
            prev,now=a.xs(arm,level="arm"),b.xs(arm,level="arm")
            parity.append(dict(fold=fold,arm=arm,n_origins=len(expected),
                archived_mse=prev.mse.mean(),refit_mse=now.mse.mean(),
                refit_minus_archived_mse=diff.mse.mean(),refit_minus_archived_mae=diff.mae.mean(),
                max_abs_mse=diff.mse.abs().max(),max_abs_mae=diff.mae.abs().max()))
        parts.append(joined)
    df=pd.concat(parts,ignore_index=True)
    if df.groupby("origin").fold.nunique().max()!=1:
        raise ValueError("Repeated origin across folds")
    return df,files,worst,pd.DataFrame(parity)


def aggregate(df,keys,baseline=True):
    g=df.groupby(keys+["arm"])
    out=g[LOSS].mean().join(g.origin.nunique().rename("n_origins")).reset_index()
    if baseline:
        for metric in LOSS:
            v=out[metric].where(out.arm=="base")
            ref=v.groupby([out[k] for k in keys]).transform("max") if keys else v.max()
            out[metric+"_gain"]=ref-out[metric]
            out[metric+"_gain_pct"]=100*(ref-out[metric])/ref
    return out


def stability(effects,intervals,pairs):
    rows,omissions=[],[]
    for a,b,m in pairs:
        key=dict(arm=a,reference=b,metric=m)
        pair=effects[(effects.arm==a)&(effects.reference==b)&(effects.metric==m)]
        seeds=pair[pair.fold=="all"].reference_minus_arm
        frame=pair[pair.fold!="all"].groupby("fold")[["reference_minus_arm","n_origins"]].mean()
        d,n=frame.reference_minus_arm,frame.n_origins
        if len(d)<2:
            raise ValueError("Need at least two time blocks for stability")
        loo=((d*n).sum()-d*n)/(n.sum()-n)
        omissions.extend(dict(**key,omitted_fold=f,gain=v) for f,v in loo.items())
        r=intervals[(intervals.arm==a)&(intervals.reference==b)&(intervals.metric==m)&
                    (intervals.fold=="all")].iloc[0]
        np.testing.assert_allclose([seeds.mean(),np.average(d,weights=n)],r.reference_minus_arm,atol=1e-11,rtol=1e-10)
        rows.append(dict(**key,gain=r.reference_minus_arm,seed_wins=int((seeds>0).sum()),seeds=len(seeds),
                         fold_wins=int((d>0).sum()),folds=len(d),worst=d.min(),worst_fold=d.idxmin(),
                         loo_min=loo.min(),loo_max=loo.max(),worst_omission=loo.idxmin(),
                         losses=" ".join(d.index[d<0]),ties=" ".join(d.index[d==0]),
                         n_origins=r.n_origins,covered_origins=r.covered_origins,covered_mean=r.covered_mean,
                         covered_lower=r.covered_lower,covered_upper=r.covered_upper,
                         stable=bool((seeds>0).all() and 2*(d>0).sum()>len(d) and loo.min()>0)))
    return pd.DataFrame(rows),pd.DataFrame(omissions)


def factorial(df,tables):
    """Use origin-level sums only for the contrast, never as forecast errors."""
    arms=["adaptive","blend_only","match_only","blend"]
    q=df[df.arm.isin(arms)].set_index(KEY)[LOSS].unstack("arm")
    def arm(name):
        return q.xs(name,level="arm",axis=1)
    sums=pd.concat([(arm(a)+arm(b)).reset_index().assign(arm=label) for a,b,label in
                    [("adaptive","blend","joint_sum"),("blend_only","match_only","separate_sum")]],ignore_index=True)
    contrasts=[("joint_sum","separate_sum",m) for m in LOSS]
    e=seed_effects(aggregate(sums,["fold","seed"],False),aggregate(sums,["seed"],False),contrasts)
    ci,_=paired_intervals(sums,contrasts,e)
    rows=[]
    for name,keys in LEVELS:
        groups=tables[name].groupby(keys) if keys else [(None,tables[name])]
        for _,g in groups:
            labels={k:g[k].iloc[0] if k in keys else "all" for k in ("fold","seed")}
            for metric in LOSS:
                a,b,c,d=g.set_index("arm").loc[arms,metric]
                joint=a-d
                extra=(c-d)-(a-b)
                np.testing.assert_allclose((a-b)+(a-c)+extra,joint,atol=1e-12)
                rows.append(dict(**labels,metric=metric,n_origins=int(g.n_origins.iloc[0]),
                    blend_before_match=a-b,blend_after_match=c-d,match_before_blend=a-c,
                    match_after_blend=b-d,joint_gain=joint,nonadditive=extra))
    result=pd.DataFrame(rows)
    ci=ci[["fold","metric","reference_minus_arm","covered_origins","covered_mean","covered_lower","covered_upper"]].copy()
    check=result[result.seed=="all"].merge(ci,on=["fold","metric"],validate="one_to_one")
    np.testing.assert_allclose(check.nonadditive,check.reference_minus_arm,atol=1e-11)
    return result,ci.rename(columns={"reference_minus_arm":"nonadditive"})


def summarize(df):
    tables={name:aggregate(df,keys) for name,keys in LEVELS}
    by_origin=df.groupby(["arm","origin"])[LOSS]
    spread=(by_origin.max()-by_origin.min()).groupby(level="arm").max()
    if spread.loc["base"].max()>1e-10:
        raise ValueError("Base losses changed across seeds")
    summary=tables["summary"]
    summary["max_seed_loss_spread"]=summary.arm.map(spread.max(axis=1))
    summary["same_scores_at_1e_minus_12"]=summary.max_seed_loss_spread<=1e-12
    e=seed_effects(tables["by_fold_seed"],tables["by_seed"],CONTRASTS)
    ci,runs=paired_intervals(df,CONTRASTS,e)
    st,loo=stability(e,ci,CONTRASTS)
    fx,fxci=factorial(df,tables)
    tables.update(effects=e,paired=ci.drop(columns="primary"),runs=runs,stability=st,
                  leave_one_out=loo,factorial=fx,factorial_intervals=fxci)
    return tables


def markdown(tables):
    lines=["# 连续融合与跨时段选型的滚动验证","",
           "所有指标在各任务原训练尺度内计算。收益为对照损失减候选损失。时段按起点数加权，三个 seed 等权。"
           "表中胜负用未舍入结果判断。详见[统计方法](statistics.md)。",""]
    def render(header,rows):
        for row in [header,["---"]*len(header),*rows]:
            lines.append("|"+"|".join(map(str,row))+"|")
        lines.append("")
    lines.extend(["## 四组消融的 MSE 收益","",
                  "前两项分别相对 adaptive 单独改变一项规则。联合收益比较 blend 与 adaptive。"
                  "非加和项等于联合收益减去两个单项收益之和，正值表示共同采用时的改善超过两项简单相加。",""])
    for_mse=tables["factorial"].query("fold=='all' and seed=='all' and metric=='mse'")
    render(["任务","仅融合","仅匹配","联合收益","非加和项"],
           [[r.task,f"{r.blend_before_match:+.7f}",f"{r.match_before_blend:+.7f}",f"{r.joint_gain:+.7f}",
             f"{r.nonadditive:+.7f}"] for r in for_mse.itertuples()])
    for task in TASKS:
        def part(name):
            t=tables[name]
            return t[t.task==task]
        lines.extend(["## "+task,"","### 全期和每个训练 seed","",
                      "每格为 MSE / MAE。逐点相同表示三个 seed 在所有起点的两项损失最大差不超过 10⁻¹²。",""])
        s=part("summary").set_index("arm")
        seeds=part("by_seed").set_index(["arm","seed"])
        def losses(row):
            return f"{row.mse:.7f} / {row.mae:.7f}"
        render(["方案","全期",*[str(j) for j in SEEDS],"比基模 MSE 降幅","逐点相同"],
               [[a,losses(s.loc[a]),*[losses(seeds.loc[(a,j)]) for j in SEEDS],
                 f"{s.loc[a].mse_gain_pct:.3f}%","是" if s.loc[a].same_scores_at_1e_minus_12 else "否"] for a in ARMS])
        lines.extend(["### 逐时段 MSE",""])
        cols=["base","adaptive","blend","fixed_blend","online","online_ridge","online_fixed_matched","free"]
        rows=[]
        for f,g in part("by_fold").groupby("fold"):
            v=g.set_index("arm")
            rows.append([f,int(v.n_origins.iloc[0]),*[f"{v.loc[a].mse:.7f}" for a in cols]])
        render(["时段","共同起点数",*cols],rows)
        lines.extend(["### 配对结果","",
                      "点估计和稳定性使用全部起点，分块区间仅覆盖足够长的连续段。未改善时段包含平局。",""])
        st=part("stability")
        st=st[(st.metric=="mse") & (st.arm=="blend")]
        render(["候选","对照","MSE 收益","胜 seed","胜时段","剔除单段最小收益","覆盖段 95% 区间","通过","未改善时段"],
               [[r.arm,r.reference,f"{r.gain:+.7f}",r.seed_wins,r.fold_wins,f"{r.loo_min:+.7f}",
                 f"[{r.covered_lower:+.7f}, {r.covered_upper:+.7f}]","是" if r.stable else "否",
                 " ".join(filter(None,[r.losses,r.ties])) or "—"] for r in st.itertuples()])
    lines.append("[逐时段逐 seed 原值](by_fold_seed.csv) · [逐 seed 配对差值](effects.csv) · "
                 "[四组消融](factorial.csv) · [MSE 和 MAE 稳定性](stability.csv) · [配对区间](paired.csv)")
    return "\n".join(lines)+"\n"


def main():
    files={k:sha(k) for k in ("summarize_blend.py","summarize_adaptive.py","weather_split_stats.py","blend_data.py",
                              "score_blend.py")}
    plan=read(ROOT/"protocol.json")
    if set(plan["tasks"])!=set(TASKS) or plan["seeds"]!=list(SEEDS) or set(plan["arms"])!=set(NEW):
        raise ValueError("Task, seed or arm set differs from protocol")
    for name in ["protocol.json","statistics.md"]:
        path=ROOT/name
        files[path.as_posix()]=sha(path)
    deltas,parts={},[]
    for task in TASKS:
        df,sources,deltas[task],parity=load(task)
        files.update(sources)
        result=summarize(df)
        result["historical_parity"]=parity
        parts.append({k:v.assign(task=task) for k,v in result.items()})
        print(task,"paired",df.origin.nunique(),"origins",flush=True)
        del df
    tables={k:pd.concat([p[k] for p in parts],ignore_index=True) for k in parts[0]}
    for name,frame in tables.items():
        path=ROOT/(name+".csv")
        frame.to_csv(path,index=False)
        files[path.as_posix()]=sha(path)
    path=ROOT/"tables.md"
    path.write_bytes(markdown(tables).encode("utf-8"))
    files[path.as_posix()]=sha(path)
    write(ROOT/"summary_lock.json",dict(tasks=list(TASKS),source=sha(__file__),max_base_error=deltas,files=files))


if __name__=="__main__":
    main()
