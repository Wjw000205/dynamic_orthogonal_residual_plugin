"""Read-only attribution of archived blend losses by period, target and actual DCT group."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
D = ROOT / "reports_blend"
OUT = D / "geometry_audit"
KEY = ["seed", "channel", "slot"]
GAINS = ["gain", "old", "delta", "harm", "old_harm", "oracle", "off_negative", "oracle_or_off"]


def read(p):
    return json.loads(p.read_text(encoding="utf8"))


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def panel(task, seeds, inputs):
    root = D / task
    lock = read(root / "evaluation.json")
    policy = root/"policy_lock.json"
    if digest(policy)!=lock["policy_lock"]:
        raise ValueError("Changed policy lock")
    inputs[policy.relative_to(ROOT).as_posix()]=lock["policy_lock"]
    protocol=read(policy)
    inputs[str((root / "evaluation.json").relative_to(ROOT).as_posix())] = digest(root / "evaluation.json")
    files = {Path(p).as_posix(): h for p, h in lock["files"].items()}
    def checked(f, name):
        p = root / f / (name + ".csv.gz")
        key = p.relative_to(ROOT).as_posix()
        if digest(p) != files[key]:
            raise ValueError("Score digest mismatch " + key)
        return p
    pieces, periods = [], []
    for f in protocol["folds"]:
        raw = pd.read_csv(checked(f, "groups"))
        a, b = [raw[raw.arm == arm].set_index(KEY).sort_index() for arm in ("blend", "blend_only")]
        if a.index.has_duplicates or set(a.index.get_level_values("seed")) != set(seeds):
            raise ValueError("Duplicate group or missing seed")
        pd.testing.assert_frame_equal(a[["start", "end", "rank", "n"]], b[["start", "end", "rank", "n"]])
        same = a.expert == b.expert
        np.testing.assert_allclose(a.gain[same], b.gain[same], atol=1e-11)
        g = a.assign(old=b.gain, old_expert=b.expert, delta=a.gain-b.gain,
                     harm=(-a.gain).clip(lower=0), old_harm=(-b.gain).clip(lower=0),
                     oracle=a.oracle_gain, off_negative=a.gain.clip(lower=0),
                     oracle_or_off=a.oracle_gain.clip(lower=0)).reset_index()
        n, c = int(g.n.iloc[0]), g.channel.nunique()
        if g.n.nunique()!=1 or (g.end-g.start!=g["rank"]).any():
            raise ValueError("Invalid interval")
        owners = g.groupby(["seed","channel"])["rank"].sum()
        if len(owners)!=len(seeds)*c or (owners!=96).any():
            raise ValueError("Missing DCT columns")
        g["rank_bin"] = pd.cut(g["rank"], [0,1,3,7,15,96], labels=["1","2-3","4-7","8-15","16-96"]).astype(str)
        g["cross8"] = (g.start<8)&(g.end>8)
        g["cross16"] = (g.start<16)&(g.end>16)
        g["cross32"] = (g.start<32)&(g.end>32)
        g["task"] = task
        g["groups"] = 1
        g["negative"] = (g.gain<0).astype(int)
        # All columns use the full fold's 96-step, all-channel, seed-averaged MSE denominator.
        g[GAINS] = g[GAINS]/(c*len(seeds))
        pieces.append(g)
        bands = pd.read_csv(checked(f,"bands"))
        band = bands[bands.arm=="blend"].groupby("band").gain.mean()
        scores = pd.read_csv(checked(f,"origins"),usecols=["arm","seed","mse"])
        scores = scores[scores.arm.isin(["base","blend","blend_only","fixed_blend"])]
        if (scores.groupby(["arm","seed"]).size()!=n).any():
            raise ValueError("Incomplete panel")
        m = scores.groupby("arm").mse.mean()
        np.testing.assert_allclose([g.gain.sum(),g.old.sum(),band.sum()],
                                   [m.base-m.blend,m.base-m.blend_only,m.base-m.blend],atol=1e-10)
        windows=root/f/"windows.json"
        inputs[windows.relative_to(ROOT).as_posix()]=digest(windows)
        ticks=read(windows)["evaluation"]
        if len(ticks)!=n:
            raise ValueError("Changed origin count")
        first,last=ticks[0],ticks[-1]
        shift = "h" if task.startswith("ETTh") else "10m"
        periods.append(dict(task=task,fold=f,first=str(np.datetime64(int(first),shift)),
            last=str(np.datetime64(int(last),shift)),n=n,base=m.base,blend=m.blend,blend_only=m.blend_only,
            fixed_blend=m.fixed_blend,**g[GAINS].sum().to_dict(),
            **{"gain_"+k:v for k,v in band.items()}))
    return pd.concat(pieces,ignore_index=True),pd.DataFrame(periods)


def summarize(g, period):
    z = g.copy()
    z[GAINS] = z[GAINS].mul(z.n/period.n.sum(),axis=0)
    z["fold"] = "all"
    a = pd.concat([g,z],ignore_index=True)
    vals = GAINS+["groups","negative"]
    def sums(keys):
        return a.groupby(["task","fold",*keys],as_index=False)[vals].sum()
    # Aggregate identical intervals/actions across seeds, retaining seed coverage.
    keys = ["task","fold","channel","start","end","old_expert","expert"]
    cases = g.groupby(keys,as_index=False)[vals].sum()
    cases = cases.sort_values(["task","fold","gain"],kind="stable").groupby(["task","fold"]).head(8)
    return dict(periods=period,channels=sums(["channel"]),ranks=sums(["rank_bin"]),
                crossing=sums(["cross8","cross16","cross32"]),worst_groups=cases)


def report(tables):
    periods, ranks, channels, cases = [tables[k] for k in ("periods","ranks","channels","worst_groups")]
    lines=["# 退化时段、通道和实际分组", "",
           "本页复算已归档的 blend 和 blend_only。二者的每个真实区间完全一致。换专家时按同一规则重新估计强度和融合权重。动作未变的组，实际贡献在 1e−11 容差内一致。所有差值都用观测 MSE。正值表示相对基模减少误差。", "",
           "时段行都除以该段全部起点、96 步、所有目标通道和三个 seed，因而通道、组和频带贡献可以相加。全期按各段起点数加权。单组表合并相同目标、区间及前后动作的 seed，仅累加出现过的贡献，不用出现次数重算分母。下列最差组、关组和去掉最差段的检查都使用事后标签，只用于定位问题。", "",
           "## 哪一段拖累了全期", ""]
    def tab(header,rows):
        for row in [header,["---"]*len(header),*rows]:
            lines.append("|"+"|".join(map(str,row))+"|")
        lines.append("")
    rows=[]
    for task,p in periods.groupby("task"):
        worst=p.loc[p.gain.idxmin()]
        rest=p[p.fold!=worst.fold]
        rows.append([task,f"{np.average(p.gain,weights=p.n):+.6f}",worst.fold,f"{worst.gain:+.6f}",
                     f"{worst.old:+.6f}",f"{np.average(rest.gain,weights=rest.n):+.6f}",int((p.gain>0).sum()),len(p)])
    tab(["任务","全期收益","最差段","该段 blend","该段 blend_only","去掉该段","正收益段数","总段数"],rows)
    lines += ["三个 ETTh1 基模都在首段退步。首段的原选型也已退步，重选进一步放大损失。剔除首段仅重算汇总，不改变后续已经使用的历史。Weather 两个任务的混合方案每月均胜过基模，但仍应与同起点的强对照比较。","",
              "## ETTh1 首段的损失在哪", ""]
    first=periods[periods.fold=="block01"].sort_values("task")
    lines += [f"首段预测起点从 {first.iloc[0]['first']} 到 {first.iloc[0]['last']}，共 660 个。末次预测仍需后续 96 步标签。四个 DCT 频段只作事后分账。换专家差为 blend 减去 blend_only 的收益。",""]
    tab(["任务","0–7","8–15","16–31","32–95","换专家差","最差通道","该通道贡献"],
        [[r.task,*[f"{r[k]:+.6f}" for k in ("gain_0-7","gain_8-15","gain_16-31","gain_32-95","delta")],
          row.channel,f"{row.gain:+.6f}"] for _,r in first.iterrows()
         for row in [channels[(channels.task==r.task)&(channels.fold==r.fold)].nsmallest(1,"gain").iloc[0]]])
    tab(["任务","最差实际组","DCT 列（含两端）","原动作 → 新动作","覆盖 seed 数","原贡献","新贡献"],
        [[r.task,r.channel,f"{r.start}–{r.end-1}",f"{r.old_expert} → {r.expert}",r.groups,
          f"{r.old:+.6f}",f"{r.gain:+.6f}"] for r in cases[cases.fold=="block01"].groupby("task").head(2).itertuples()])
    lines += ["DLinear 的 HULL 第 0 列本身已是秩 1，仍在三个 seed 上从 TCN 换成 ridge0.1 后严重退化。沿当前坐标继续细切无法修复这个方向。OLinear 的 HUFL 和 MUFL、PatchTST 的 HUFL 和 MUFL 也应单独复核。","",
              "## 组太宽能解释多少", "",
              "下表分母是该段所有负贡献的绝对值之和，避免用正负抵消后的净损失算比例。按组秩分类，同一组只计一次。跨过第 8 列的组另列，与秩分类重叠。",""]
    rows=[]
    for _,r in first.iterrows():
        h=ranks[(ranks.task==r.task)&(ranks.fold==r.fold)].set_index("rank_bin").harm
        cross=tables["crossing"]
        a=cross[(cross.task==r.task)&(cross.fold==r.fold)&cross.cross8].harm.sum()
        rows.append([r.task,f"{r.harm:.6f}",*[f"{100*h.get(k,0.)/r.harm:.1f}%" for k in ("1","2-3","4-7","8-15","16-96")],f"{100*a/r.harm:.1f}%"])
    tab(["任务","总负贡献","秩 1","秩 2–3","秩 4–7","秩 8–15","秩 ≥16","跨第 8 列"],rows)
    lines += ["较宽的组可能让相反的方向共享同一个动作和强度。但若损失集中在窄组，盲目增加 K 的解释力有限。不同秩承接的频率与残差能量并不相同，不能用这些占比推断小组本身致害。","",
              "## 保持当前组和动作能否挽回首段", "",
              "保留实际静态与在线两条系数轨迹，允许各组知道全段标签后重新选一个常数融合比例。该参照只能在两端之间移动。若最佳比例仍造成负收益，继续调这一个比例无法修复。允许关组时，只关闭事后贡献为负的整组。全部数值仍是相对基模的该段收益。",""]
    tab(["任务","已执行","仅重选融合比例","仅关闭负贡献组","重选比例再允许关闭"],
        [[r.task,*[f"{getattr(r,k):+.6f}" for k in ("gain","oracle","off_negative","oracle_or_off")]] for r in first.itertuples()])
    lines += ["这些是不同决策权限的事后参照，不可相加。关闭和换动作可避免两条轨迹共同犯错。是否该改变边界仍需比较相同动作与更新规则下的独立滚动结果。","",
              "## 小收益也有不同原因","",
              "ETTh1 第二段的共同弱点转到第 8–15 列。三个基模在这八列上都产生负贡献，0–7 列在前两项已经恢复正收益。Weather 两项最小绝对收益均出现在 12 月。该月低频仍是正贡献主体，基模的 MSE 也相对较低。",""]
    tab(["任务","时段","基模 MSE","净收益","相对降幅","0–7","8–15","16–31","32–95","最差通道","该通道贡献"],
        [[r.task,r.fold,f"{r.base:.6f}",f"{r.gain:+.6f}",f"{100*r.gain/r.base:.2f}%",
          *[f"{r[k]:+.6f}" for k in ("gain_0-7","gain_8-15","gain_16-31","gain_32-95")],
          row.channel,f"{row.gain:+.6f}"] for _,r in periods[periods.fold.isin(["block02","2025-12"])].sort_values("task").iterrows()
         for row in [channels[(channels.task==r.task)&(channels.fold==r.fold)].nsmallest(1,"gain").iloc[0]]])
    lines += ["ETTh1 OLinear 第二段的 HUFL 与 MUFL 在相同分组下由 +0.002012、+0.001110 变成 −0.004666、−0.003821。PatchTST 第二段 32–95 列虽贡献 +0.006813，仍不足以抵消第 8–15 列的损失。下一次验证值得单独检查这些目标和频段能否在标签到达前识别错误替换。","",
              "[复算入口](../../audit_blend_cases.py) · [每段与频段](cases_periods.csv) · [通道](cases_channels.csv) · [秩](cases_ranks.csv) · [跨界](cases_crossing.csv) · [各段最差八组](cases_worst_groups.csv) · [摘要哈希](cases_lock.json)","",
              "CSV 中 gain / old 分别为 blend / blend_only 的实际贡献，delta 为两者之差，harm 为负贡献绝对值合计。oracle 为事后重选融合比例，off_negative 为仅关组，oracle_or_off 同时允许重选和关闭。groups 与 negative 为组记录数，跨 seed 的记录共享同一批观测。worst_groups 的 end 为右开端点。"]
    return "\n".join(lines)+"\n"


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    config=read(D/"protocol.json")
    inputs={"reports_blend/protocol.json":digest(D/"protocol.json")}
    results=[summarize(*panel(task,config["seeds"],inputs)) for task in config["tasks"]]
    tables={k:pd.concat([r[k] for r in results],ignore_index=True) for k in results[0]}
    files={}
    for k,v in tables.items():
        path=OUT/f"cases_{k}.csv"
        v.to_csv(path,index=False)
        files[path.name]=digest(path)
    path=OUT/"cases.md"
    path.write_bytes(report(tables).encode("utf8"))
    files[path.name]=digest(path)
    (OUT/"cases_lock.json").write_text(json.dumps(dict(source=digest(Path(__file__)),inputs=inputs,files=files),indent=2)+"\n",encoding="utf8")


if __name__=="__main__":
    main()
