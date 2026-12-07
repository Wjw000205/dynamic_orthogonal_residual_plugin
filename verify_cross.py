"""Read-only audit of cross-task results. Recompute aggregate losses from paired origins."""
from functools import lru_cache
import gzip
from itertools import combinations
import json
from pathlib import Path, PureWindowsPath

import numpy as np
import pandas as pd

import cross_geometry as geometry
import summarize_cross
import verify_online
from cross_fixed import summary as fixed_summary
from cross_geometry import ALL, BANDS, REFERENCE, directory, folds
from cross_study import PLAN, ROOT, SEEDS, TASKS
from gain_runtime import read_plans
from native import sha
from oci_study import read
from online_policy import CONFIG, H

CUTS = ROOT / "cuts"
LEVELS = {"summary": [], "by_seed": ["seed"], "by_fold": ["fold"], "by_fold_seed": ["fold", "seed"]}
KEY = ["fold", "seed", "origin"]
digest = lru_cache(maxsize=None)(sha)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def check(path, expected):
    require(digest(Path(path)) == expected, f"Changed artifact {path}")


def files(entries):
    for path, expected in entries.items():
        check(path.replace(chr(92), "/"), expected)


def receipt(path):
    record = read(path)
    files(record["files"])
    return record


def same(actual, expected):
    pd.testing.assert_frame_equal(actual.reset_index(drop=True), expected.reset_index(drop=True),
                                  check_dtype=False, check_exact=False, atol=1e-10, rtol=1e-10)


def table(path):
    return pd.read_csv(path, float_precision="round_trip", keep_default_na=False, na_values=[""])


def native_binding(task):
    root = directory(task)
    info = read(root/"native.json")
    meta = info["identity"]
    native = Path("reports")/task
    manifest = native/"cache/manifest.json"
    if task.startswith("weather"):
        cache = ROOT/"cache"/task
        require(read(cache/"meta.json") == info, "Changed Weather metadata")
        check(manifest, meta["native_manifest"])
        check(meta["checkpoint"], meta["base_checkpoint"])
        check(native/"resolved_configs/native.json", meta["native_config"])
        check("reports_online/data/source_receipt.json", meta["extension"])
        matrices = meta["matrices"]
        binding = digest(cache/"meta.json")
    else:
        cache = ROOT/"cache"/(task+".npz")
        with np.load(cache, allow_pickle=False) as archive:
            require(json.loads(archive["meta"].item()) == info, "Changed ETTh1 metadata")
        check(manifest, meta["manifest_sha"])
        parts = PureWindowsPath(read(manifest)["checkpoint"]).parts
        check(native.joinpath(*parts[parts.index("ckpt"):]), meta["checkpoint_hash"])
        check(native/"resolved_configs/native.json", meta["native_config_id"])
        matrices = meta["matrix_hashes"]
        binding = digest(cache)
    for name, expected in matrices.items():
        check(native/"inputs"/name, expected)
    return info, binding


def task_locks(task):
    root = directory(task)
    policy = root/"policy_lock.json"
    lock = receipt(policy)
    scored = receipt(root/"evaluation.json")
    check(policy, scored["policy_lock"])
    files(scored["code"])
    require(scored["max_gain_identity_error"] <= 1e-8, "Risk decomposition failed")
    cert = receipt(root/"ceiling_check.json")
    check("cross_ceiling.py", cert["source"])
    require(cert["input_count"] == len(lock["folds"])*len(SEEDS), "Incomplete certificates")
    info, binding = native_binding(task)
    history = []
    for window in sorted(root.glob("*/windows.json"), key=lambda p: read(p)["start"]):
        w = read(window)
        fold = window.parent.name
        periods = [w[k] for k in ("fit", "p0", "p1", "p2", "p3", "evaluation") if w[k]]
        require(len(w["fit"]) == 384 and min(w["fit"]) >= info["first_allowed"], "Bad fit period")
        require(all(np.all(np.diff(x)>0) for x in periods), "Repeated or unordered origins")
        require(all(max(a)+H <= min(b) for a,b in zip(periods, periods[1:])), "Overlapping labels")
        require(max(max(w[k], default=-10**12) for k in ("fit","p0","p1","p2","p3"))+H <= w["start"],
                "Unsettled labels at block start")
        require(bool(w["evaluation"]) == (fold in lock["folds"]), "Inconsistent evaluation split")
        if w["evaluation"]:
            require(min(w["evaluation"]) >= w["start"] and max(w["evaluation"])+H <= w["end"],
                    "Evaluation outside block")
            if task.startswith("ETTh1"):
                require(w["start"] >= info["test_end"], "ETTh1 evaluation before official test end")
        for seed in SEEDS:
            folder = window.parent/str(seed)
            fit = read(folder/"fit.json")
            ident = fit["identity"]
            files(ident["inputs"]["files"])
            check(window, ident["window"])
            expected = [(root/f/str(seed)/"calibration.npz").as_posix() for f in history[-3:][::-1]]
            require(list(ident["prior"]) == expected, "Wrong calibration history")
            files(ident["prior"])
            check(folder/"calibration.npz", fit["matrix"])
            check(folder/"heads.pt", fit["heads"])
            check(folder.parent/"ridge.pt", fit["ridge"])
            if w["evaluation"]:
                check(folder/"plans.json.gz", fit["plans"])
                m = read_plans(folder)
                fields = dict(task=task, fold=fold, seed=seed, version=PLAN["version"], start=w["start"],
                              end=w["end"], history=336, base=binding, channels=info["channels"],
                              online_config=CONFIG, heads_sha=fit["heads"], ridge_sha=fit["ridge"])
                require(all(m[k] == v for k,v in fields.items()), "Model binding mismatch")
        history.append(fold)


def cut_plans(task):
    root = CUTS/task
    selection = receipt(root/"selection.json")
    scored = receipt(root/"evaluation.json")
    check(root/"selection.json",scored["files"][(root/"selection.json").as_posix()])
    require(selection["files"].items() <= scored["files"].items(), "Selection changed after lock")
    boundaries = table(root/"boundaries.csv")
    require((boundaries.calibration_gain+1e-10 >= boundaries.fixed_calibration_gain).all(),
            "Learned cuts worse than feasible original cuts on their own selection criterion")
    seen = 0
    for fold in folds(task):
        for seed in SEEDS:
            rows = boundaries[(boundaries.fold==fold)&(boundaries.seed==seed)].set_index(["position","band"])
            with gzip.open(root/f"{fold}_{seed}.json.gz","rt",encoding="utf8") as stream:
                plans = json.load(stream)
            channels = read_plans(directory(task)/fold/str(seed))["channels"]
            require(len(channels)==len(plans) and len(rows)==2*len(plans), "Missing cut channels")
            for c,t in enumerate(plans):
                np.testing.assert_array_equal(t["q"],np.eye(8))
                pieces = []
                for band,lo,hi,k in [("low",0,8,4),("high",8,96,3)]:
                    row = rows.loc[(c,band)]
                    edges = list(map(int,row.edges.split()))
                    require(row.channel==channels[c] and len(edges)==k+1 and edges[0]==lo and
                            edges[-1]==hi and min(np.diff(edges))>0,"Invalid cut interval")
                    pieces.extend(list(range(a,b)) for a,b in zip(edges,edges[1:]))
                require([g["cols"] for g in t["groups"]]==pieces and
                        all(0<=g["action"]<=4 and 0<=g["alpha"]<=1 for g in t["groups"]),
                        "Cut plan disagrees with recorded boundaries or action limits")
            seen += len(rows)
    require(seen==len(boundaries), "Unexpected boundary rows")


def controls(task):
    root = directory(task)
    fixed = ROOT/"fixed"/task
    record = receipt(fixed/"receipt.json")
    files(record["inputs"])
    require(record["max_replay_error"]<=1e-10, "Fixed control replay mismatch")
    cut_plans(task)
    panel = pd.concat([table(fixed/f/"origins.csv.gz") for f in folds(task)],ignore_index=True)
    original = pd.concat([table(root/f/"origins.csv.gz") for f in folds(task)],ignore_index=True)
    base = original[original.arm=="base"][KEY+["mse"]].rename(columns={"mse":"base"})
    cuts = table(CUTS/task/"origins.csv.gz").assign(task=task,arm="cuts")
    for frame,count in [(panel,5),(cuts,1)]:
        paired = frame.merge(base,on=KEY,validate="many_to_one")
        require(len(paired)==len(frame)==count*len(base) and not frame.duplicated(KEY+["arm"]).any(),
                "Unmatched control origins")
        np.testing.assert_allclose(paired.base-paired.mse,paired.low+paired.high,atol=1e-10,rtol=0)
    controls = pd.concat([cuts,panel[panel.arm.isin(["online_fixed_ridge","online_ridge"])]])
    for name,keys in LEVELS.items():
        same(table(fixed/(name+".csv")),fixed_summary(panel,keys))
        g = controls.groupby(["task",*keys,"arm"])
        stats = g[["mse","mae","low","high"]].mean().join(g.origin.nunique().rename("n_origins")).reset_index()
        stored = table(CUTS/(name+".csv"))
        same(stored[stored.task==task],stats)
    return sorted(base.origin.unique())


def geometry_tables():
    states, records, slots, parts, distances = {}, [], [], [], []
    for task in ALL:
        state, r, s, p, d = geometry.collect(task)
        states[task] = state
        records.extend(r)
        slots.extend(s)
        parts.extend(p)
        distances.extend(d)
    for a,b in combinations(ALL,2):
        if a.split("_")[0]!=b.split("_")[0]:
            continue
        require(states[a].keys()==states[b].keys(),"Mismatched geometry identities")
        for (fold,seed,c),left in states[a].items():
            for band,x in left.items():
                y = states[b][fold,seed,c][band]
                distances.append(dict(task=a,fold=fold,seed=seed,position=c,band=band,reference=b,
                                      distance=geometry.distance(x,y),K_changed=len(x)!=len(y)))
    geometry_rows, slot_rows, gains, pairs = map(pd.DataFrame,(records,slots,parts,distances))
    slot_rows["low_dct_projector_diagonal"] = slot_rows.low_dct_projector_diagonal.replace("",np.nan)
    pairs["changed"] = pairs.distance>1e-9
    for name,expected in [("geometry",geometry_rows),("slots",slot_rows),("band_channels",gains),("distances",pairs)]:
        same(table(ROOT/(name+".csv.gz")),expected)
    fields = ["task","fold","seed","position"]
    require((slot_rows.groupby(fields)["rank"].sum()==96).all(),"Wrong joint rank")
    shape = geometry_rows.groupby(["task","band"],as_index=False).agg(
        K_mean=("K","mean"),K_min=("K","min"),K_max=("K","max"),total_mean=("K_total","mean"),
        total_min=("K_total","min"),total_max=("K_total","max"),mixed_fraction=("mixed_fraction","mean"),
        noncontiguous=("noncontiguous","sum"),groups=("groups","sum"),vs_fixed=("vs_fixed","mean"))
    same(table(ROOT/"geometry_summary.csv"),shape)
    distance = pairs.groupby(["task","reference","band"],as_index=False).agg(
        count=("changed","size"),changed=("changed","mean"),K_changed=("K_changed","mean"),distance=("distance","mean"))
    same(table(ROOT/"distance_summary.csv"),distance)
    keys = ["task","fold","seed","arm"]
    bands = gains.groupby(keys+["band"],as_index=False).agg(gain=("gain","mean"),n=("n","first"))
    same(table(ROOT/"band_by_fold_seed.csv"),bands)
    total = table(ROOT/"by_fold_seed.csv").set_index(keys)
    by_origin = bands.groupby(keys).gain.agg(["size","sum"])
    require((by_origin["size"]==len(BANDS)).all(),"Missing bands")
    np.testing.assert_allclose(by_origin["sum"],total.loc[by_origin.index,"mse_gain"],atol=1e-10,rtol=0)
    means = bands.groupby(["task","fold","arm","band"],as_index=False).agg(gain=("gain","mean"),n=("n","first"))
    means["weighted"] = means.gain*means.n
    means["win"] = means.gain>0
    final = means.groupby(["task","arm","band"],as_index=False).agg(weighted=("weighted","sum"),n=("n","sum"),
        positive_folds=("win","sum"),folds=("win","size"),worst=("gain","min"))
    final["gain"] = final.weighted/final.n
    same(table(ROOT/"band_summary.csv"),final)
    overall = table(ROOT/"summary.csv").set_index(["task","arm"])
    contributions = final.groupby(["task","arm"]).gain.sum()
    np.testing.assert_allclose(contributions,overall.loc[contributions.index,"mse_gain"],atol=1e-10,rtol=0)
    print("Verified",len(states),"task geometries,",len(slot_rows),"groups and",len(by_origin),"band sums")


def main():
    verify_online.main()
    for root, source in [(ROOT,"summarize_cross.py"),(CUTS,"summarize_cuts.py")]:
        summary = receipt(root/"summary_lock.json")
        check(source,summary["source"])
        require(summary["tasks"]==ALL,"Incomplete summary task list")
    runtime = receipt(ROOT/"runtime_check.json")
    files(runtime["sources"])
    require(runtime["status"]=="passed" and {r["task"] for r in runtime["rows"]}==set(TASKS),
            "Incomplete stream replay")
    calendars = {}
    for task in ALL:
        if task!=REFERENCE:
            task_locks(task)
        ticks = controls(task)
        station = task.split("_")[0]
        require(calendars.setdefault(station,ticks)==ticks,"Backbones scored on different origins")
        for name,expected in summarize_cross.summarize(task).items():
            stored = table(ROOT/(name+".csv"))
            if "losses" in expected:
                expected["losses"] = expected.losses.replace("",np.nan)
            same(stored[stored.task==task],expected)
        print(task,len(ticks),"origins verified",flush=True)
    geometry_tables()
    print("Verified cross-task identities, timelines, paired results, fixed controls and contiguous cuts.")


if __name__=="__main__":
    main()
