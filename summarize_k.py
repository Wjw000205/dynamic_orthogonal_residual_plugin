"""Within-task paired assessment of variable-K policies and locked prior controls."""
from pathlib import Path

import numpy as np
import pandas as pd

from cross_geometry import ALL, directory, folds
from k_data import ROOT, SEEDS
from native import sha, write
from oci_study import read
from summarize_adaptive import paired_intervals, seed_effects
from train_gain import verify

CROSS = Path("reports_cross")
LOSSES = ["mse", "mae"]
KEY = ["fold", "seed", "origin", "arm"]
NEW = ["base", "adaptive", "fixed", "fixed_ridge", "unpenalized", "static", "always", "ridge", "seven"]
OLD = ["online", "online_ridge", "cal_ridge", "ridge_constant"]
FIXED = ["online_fixed_matched", "online_fixed_ridge"]
ARMS = NEW + OLD + FIXED + ["free"]
PAIRS = [("adaptive", b) for b in ARMS if b != "adaptive"]
PAIRS += [("ridge", b) for b in ("base", "fixed_ridge", "online_fixed_ridge", "online", "online_ridge", "free", "ridge_constant")]
PAIRS += [(a, "base") for a in ARMS if a not in ("base", "adaptive", "ridge")]
CONTRASTS = [(a, b, loss) for a, b in PAIRS for loss in LOSSES]


def panel(path):
    return pd.read_csv(path, usecols=KEY+LOSSES)


def validate(df, fold, origins, arms):
    if (set(df.fold) != {fold} or set(df.seed) != set(SEEDS) or set(df.arm) != set(arms)
            or len(df) != len(origins)*len(SEEDS)*len(arms) or df.duplicated(KEY).any()
            or not np.isfinite(df[LOSSES]).all().all() or df[LOSSES].min().min() < 0):
        raise ValueError(f"Incomplete paired panel in {fold} for {arms}")
    np.testing.assert_array_equal(np.sort(df.origin.unique()), origins)


def load(task):
    current, old = ROOT/task, directory(task)
    fixed, free = CROSS/"fixed"/task, CROSS/"free"/task
    locks = [current/"training_lock.json", current/"evaluation.json", current/"controls.json", old/"evaluation.json",
             fixed/"receipt.json", free/"evaluation.json"]
    files = {}
    recorded = set()
    for p in locks:
        receipt = verify(p)
        files[p.as_posix()] = sha(p)
        recorded.update(Path(k).as_posix() for k in receipt["files"])

    def checked(path):
        if path.as_posix() not in recorded:
            raise ValueError(f"Score file outside evaluation locks: {path}")
        return panel(path)

    movable = checked(free/"origins.csv.gz")
    if set(movable.fold) != set(folds(task)):
        raise ValueError("Wrong legacy free-boundary folds")
    parts, parity = [], []
    max_base_delta = 0.
    for f in folds(task):
        new = checked(current/f/"origins.csv.gz")
        controls = checked(current/f/"controls.csv.gz")
        archived = checked(old/f/"origins.csv.gz")
        matched = checked(fixed/f/"origins.csv.gz")
        windows = old/f/"windows.json"
        files[windows.as_posix()] = sha(windows)
        expected = read(windows)["evaluation"]
        if list(read(current/f/"windows.json")["evaluation"])!=list(expected):
            raise ValueError("The archived and refitted origin schedules differ")
        validate(new, f, expected, NEW)
        legacy = ["base",*OLD,*FIXED,"free"]
        validate(controls, f, expected, legacy)
        baseline = archived[archived.arm=="base"]
        validate(baseline, f, expected, ["base"])
        past = baseline.set_index(KEY).sort_index()[LOSSES]
        now = new[new.arm=="base"].set_index(KEY).sort_index()[LOSSES]
        pd.testing.assert_index_equal(past.index, now.index)
        np.testing.assert_allclose(now, past, atol=1e-9, rtol=1e-7)
        max_base_delta = max(max_base_delta, float((past-now).abs().max().max()))
        history = pd.concat([archived[archived.arm.isin(["base",*OLD])], matched[matched.arm.isin(FIXED)],
                             movable[movable.fold==f]], ignore_index=True)
        validate(history, f, expected, legacy)
        a, b = [p.set_index(KEY).sort_index()[LOSSES] for p in (history,controls)]
        pd.testing.assert_index_equal(a.index, b.index)
        diff = b-a
        for arm, values in diff.groupby(level="arm"):
            parity.append(dict(fold=f,arm=arm,n_origins=values.index.get_level_values("origin").nunique(),
                archived_mse=a.xs(arm,level="arm").mse.mean(),refit_mse=b.xs(arm,level="arm").mse.mean(),
                refit_minus_archived_mse=values.mse.mean(),refit_minus_archived_mae=values.mae.mean(),
                max_abs_mse=values.mse.abs().max(),max_abs_mae=values.mae.abs().max()))
        control_base = b[b.index.get_level_values("arm")=="base"]
        np.testing.assert_allclose(control_base, now, atol=1e-9, rtol=1e-7)
        max_base_delta = max(max_base_delta,float((control_base-now).abs().max().max()))
        joined = pd.concat([new,controls[controls.arm!="base"]],ignore_index=True)
        validate(joined, f, expected, ARMS)
        parts.append(joined)
    df = pd.concat(parts, ignore_index=True)
    if df.groupby("origin").fold.nunique().max()!=1:
        raise ValueError("Repeated origin across folds")
    return df, files, max_base_delta, pd.DataFrame(parity)


def aggregate(df, keys):
    g = df.groupby(keys+["arm"])
    out = g[LOSSES].mean().join(g.origin.nunique().rename("n_origins")).reset_index()
    for metric in LOSSES:
        v = out[metric].where(out.arm=="base")
        ref = v.groupby([out[k] for k in keys]).transform("max") if keys else v.max()
        out[metric+"_gain"] = ref-out[metric]
        out[metric+"_gain_pct"] = 100*(ref-out[metric])/ref
    return out


def stability(effects, intervals):
    rows, omissions = [], []
    for a, b, metric in CONTRASTS:
        key = dict(arm=a, reference=b, metric=metric)
        pair = effects[(effects.arm==a)&(effects.reference==b)&(effects.metric==metric)]
        by_seed = pair[pair.fold=="all"].reference_minus_arm
        frame = pair[pair.fold!="all"].groupby("fold")[["reference_minus_arm","n_origins"]].mean()
        d, n = frame.reference_minus_arm, frame.n_origins
        loo = ((d*n).sum()-d*n)/(n.sum()-n)
        omissions.extend(dict(**key, omitted_fold=f, gain=value) for f,value in loo.items())
        r = intervals[(intervals.arm==a)&(intervals.reference==b)&
                      (intervals.metric==metric)&(intervals.fold=="all")].iloc[0]
        np.testing.assert_allclose([by_seed.mean(),np.average(d, weights=n)], r.reference_minus_arm,
                                   atol=1e-11, rtol=1e-10)
        rows.append(dict(**key, gain=r.reference_minus_arm, seed_wins=int((by_seed>0).sum()), seeds=len(by_seed),
                         fold_wins=int((d>0).sum()), folds=len(d), worst=d.min(), worst_fold=d.idxmin(),
                         loo_min=loo.min(), loo_max=loo.max(), worst_omission=loo.idxmin(),
                         losses=" ".join(d.index[d<0]), ties=" ".join(d.index[d==0]),
                         n_origins=r.n_origins, covered_origins=r.covered_origins, covered_mean=r.covered_mean,
                         covered_lower=r.covered_lower, covered_upper=r.covered_upper,
                         stable=bool((by_seed>0).all() and 2*(d>0).sum()>len(d) and loo.min()>0)))
    return pd.DataFrame(rows), pd.DataFrame(omissions)


def summarize(df):
    tables = {name:aggregate(df, keys) for name,keys in
              [("summary",[]),("by_seed",["seed"]),("by_fold",["fold"]),("by_fold_seed",["fold","seed"])]}
    # Identical losses across seeds can occur for deterministic policies. Check every origin.
    by_origin = df.groupby(["arm","origin"])[LOSSES]
    spread = (by_origin.max()-by_origin.min()).groupby(level="arm").max()
    if spread.loc["base"].max()>1e-10:
        raise ValueError("Base score changed across seeds")
    summary = tables["summary"]
    summary["max_seed_loss_spread"] = summary.arm.map(spread.max(axis=1))
    summary["same_scores_at_1e_minus_12"] = summary.max_seed_loss_spread<=1e-12
    e = seed_effects(tables["by_fold_seed"], tables["by_seed"], CONTRASTS)
    intervals, runs = paired_intervals(df, CONTRASTS, e)
    st, loo = stability(e, intervals)
    tables.update(effects=e, paired=intervals.drop(columns="primary"), runs=runs, stability=st, leave_one_out=loo)
    return tables


def markdown(tables):
    lines = ["# 自适应分组的滚动预测结果", "",
             "所有数值按任务单独计算，MSE 和 MAE 越低越好。收益等于对照误差减候选误差。"
             "各时段按起点数加权，每个起点先平均三个 seed。详见[统计方法](statistics.md)。", ""]
    def render(header, rows):
        for row in [header, ["---"]*len(header), *rows]:
            lines.append("|"+"|".join(map(str,row))+"|")
        lines.append("")
    lines.extend(["## 混合候选池与限岭候选池","",
                  "正值表示允许选择神经专家后 MSE 降低。两种候选池分别确定分组、专家和更新规则，因此差值衡量整套决策的变化。",""])
    comparison = tables["mixed_vs_ridge"]
    render(["任务","限岭减混合 MSE","改善 seed","改善时段","剔除单段最小收益","通过"],
           [[r.task,f"{r.gain:+.7f}",f"{r.seed_wins}/{r.seeds}",f"{r.fold_wins}/{r.folds}",
             f"{r.loo_min:+.7f}","是" if r.stable else "否"]
            for r in comparison[comparison.metric=="mse"].itertuples()])
    for task in ALL:
        def part(name):
            df = tables[name]
            return df[df.task==task]
        lines.extend(["## "+task,"","### 全期及每个训练 seed","",
                      "每个单元格按 MSE / MAE 排列。逐点相同表示三个 seed 在各起点上的两种损失最大差均不超过 10⁻¹²。",""])
        s = part("summary").set_index("arm")
        seeds = part("by_seed").set_index(["arm","seed"])
        def losses(row):
            return f"{row.mse:.7f} / {row.mae:.7f}"
        render(["方案","全期",*[str(j) for j in SEEDS],"比基模 MSE 降幅","逐点相同"],
               [[a,losses(s.loc[a]),*[losses(seeds.loc[(a,j)]) for j in SEEDS],
                 f"{s.loc[a].mse_gain_pct:.3f}%","是" if s.loc[a].same_scores_at_1e_minus_12 else "否"] for a in ARMS])
        lines.extend(["### 时段表现",""])
        arms = ["base","adaptive","fixed","ridge","fixed_ridge","seven","online","online_ridge","online_fixed_ridge","free"]
        f = part("by_fold")
        rows = []
        for fold,g in f.groupby("fold"):
            v = g.set_index("arm")
            rows.append([fold,int(v.n_origins.iloc[0]),*[f"{v.loc[a].mse:.7f}" for a in arms]])
        render(["时段","共同起点数",*arms],rows)
        lines.extend(["### 配对稳定性","",
                      "点估计使用全部起点。条件区间只覆盖足够长的连续段。未改善时段包含平局。",""])
        st = part("stability")
        st = st[(st.metric=="mse")&st.arm.isin(["adaptive","ridge"])]
        render(["候选","对照","MSE 收益","胜 seed","胜时段","剔除单段最小收益","覆盖段 95% 区间","通过","未改善时段"],
               [[r.arm,r.reference,f"{r.gain:+.7f}",f"{r.seed_wins}/{r.seeds}",f"{r.fold_wins}/{r.folds}",
                 f"{r.loo_min:+.7f}",f"[{r.covered_lower:+.7f}, {r.covered_upper:+.7f}]",
                 "是" if r.stable else "否"," ".join(filter(None,[r.losses,r.ties])) or "—"] for r in st.itertuples()])
    lines.append("[逐时段逐 seed 原值](by_fold_seed.csv) · [逐 seed 差值](effects.csv) · "
                 "[MSE 和 MAE 稳定性](stability.csv) · [配对区间](paired.csv)")
    return "\n".join(lines)+"\n"


def main():
    files = {k:sha(k) for k in ("summarize_k.py","summarize_adaptive.py","weather_split_stats.py","cross_geometry.py")}
    protocol = ROOT/"protocol.json"
    plan = read(protocol)
    if set(plan["tasks"])!=set(ALL) or plan["seeds"]!=list(SEEDS) or set(plan["arms"])!=set(NEW)-{"base"}:
        raise ValueError("Task, seed or arm set differs from protocol")
    files[protocol.as_posix()] = sha(protocol)
    guide = ROOT/"statistics.md"
    files[guide.as_posix()] = sha(guide)
    deltas, parts = {}, []
    for task in ALL:
        df, sources, deltas[task], parity = load(task)
        files.update(sources)
        result = summarize(df)
        result["historical_parity"] = parity
        parts.append({k:v.assign(task=task) for k,v in result.items()})
        print(task,"paired",df.origin.nunique(),"origins",flush=True)
    tables = {k:pd.concat([p[k] for p in parts],ignore_index=True) for k in parts[0]}
    st = tables["stability"]
    tables["mixed_vs_ridge"] = st[(st.arm=="adaptive")&(st.reference=="ridge")]
    for name,frame in tables.items():
        path = ROOT/(name+".csv")
        frame.to_csv(path,index=False)
        files[path.as_posix()] = sha(path)
    path = ROOT/"tables.md"
    path.write_bytes(markdown(tables).encode("utf-8"))
    files[path.as_posix()] = sha(path)
    write(ROOT/"summary_lock.json",dict(tasks=ALL,source=sha(__file__),max_base_error=deltas,files=files))


if __name__=="__main__":
    main()
