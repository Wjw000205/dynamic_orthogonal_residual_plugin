"""Recompute and verify task-specific hindsight references after scoring."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from native import sha, write
from oci_study import read
from soft_ceiling import BINS, best_scale, cert_for, verify_soft


ROOT = Path("reports_cross")
KEYS = ["fold", "seed", "channel"]
FIELDS = ["low", "power_low", "high", "power_high", "base", "relaxed", "relaxed_low"]
TOL = 2e-9


def inputs(path):
    with np.load(path, allow_pickle=False) as data:
        labels = data["channels"].astype(str).tolist()
        n = int(data["n"])
        values = {key: data[key].astype(np.float64) for key in FIELDS}
    count = len(labels)
    if n <= 0 or not count or len(set(labels)) != count:
        raise ValueError(f"Invalid labels or sample count in {path}")
    for key, value in values.items():
        shape = (count,)
        if key in ("low", "power_low"):
            shape += (7, 8, 8)
            np.testing.assert_allclose(value, value.swapaxes(-2,-1), atol=1e-11, rtol=1e-10)
        if key in ("high", "power_high"):
            shape += (7, 88)
        if value.shape != shape or not np.isfinite(value).all():
            raise ValueError(f"Bad {key} moments in {path}")
        if value.ndim > 1 and np.any(value[:,0]):
            raise ValueError("Disabled expert must have zero moments")
    if (np.linalg.eigvalsh(values["power_low"]).min() < -TOL
            or values["power_high"].min() < -TOL or values["base"].min() < 0):
        raise ValueError("Invalid energy")
    return labels, n, values


def save_certificate(path, source, data):
    rows = [cert_for(d,v) for d,v in zip(data["low"],data["power_low"])]
    arrays = {k: np.stack([row[k] for row in rows]) for k in rows[0] if k.startswith("soft_")}
    with NamedTemporaryFile(dir=path.parent, delete=False, suffix=".npz") as temp:
        np.savez_compressed(temp, input_sha=sha(source), bins=BINS, **arrays)
    Path(temp.name).replace(path)


def solve(job):
    path, check = job
    labels, n, data = inputs(path)
    seed = int(path.stem.split("_")[-1])
    cert = path.with_name(f"ceiling_{seed}.npz")
    rows = []
    with threadpool_limits(limits=1, user_api="blas"):
        if not check and not cert.exists():
            save_certificate(cert,path,data)
        with np.load(cert, allow_pickle=False) as saved:
            if saved["input_sha"].item() != sha(path) or int(saved["bins"]) != BINS:
                raise ValueError(f"Changed input for {cert}")
            q, action, alpha, bound = [saved["soft_"+k] for k in ("q","actions","alpha","bound")]
        for i,channel in enumerate(labels):
            summary = verify_soft(data["low"][i], data["power_low"][i], q[i], action[i], alpha[i], bound[i])
            high = best_scale(data["high"][i],data["power_high"][i])[0].max(axis=0).sum()
            relaxed = data["relaxed"][i]
            low = data["relaxed_low"][i]
            if min(low-summary["lower"], relaxed-low-high, data["base"][i]-relaxed) < -TOL:
                raise ArithmeticError("A feasible action exceeds its pointwise relaxation")
            rows.append(dict(fold=path.parent.name, seed=seed, channel=channel, n=n, base=data["base"][i],
                             lower=summary["lower"]+high, upper=summary["upper"]+high, relaxed=relaxed,
                             relaxed_low=low, high=high, min_slack=summary["min_slack"],
                             orth_error=summary["orth_error"]))
    return cert, rows


def merge_groups(bounds, groups, sources):
    """Take the per-target union with the three pointwise low-strength policies."""
    keys = KEYS+["arm"]
    if groups.duplicated(keys+["slot"]).any():
        raise ValueError("Duplicate group evidence")
    totals = groups.groupby(keys)[["gain","high_gain","oracle"]].sum().reset_index()
    totals["n"] = groups.groupby(keys).n.first().to_numpy()
    best = totals[totals.arm.isin(sources)].copy()
    best["free"] = best.oracle + best.high_gain
    wide = best.pivot(index=KEYS,columns="arm",values="free")
    if set(wide.columns)!=set(sources) or wide.isna().any().any():
        raise ValueError("Incomplete online source panel")
    out = bounds.merge(wide.reset_index(),on=KEYS,validate="one_to_one",how="outer")
    if out.isna().any().any():
        raise ValueError("Mismatched targets or missing bounds")
    free = out[sources].max(axis=1)
    out["union_lower"] = np.maximum(out.lower,free)
    out["union_upper"] = np.maximum(out.upper,free)
    audit = totals.merge(out,on=KEYS+["n"],how="left",validate="many_to_one")
    if (audit.isna().any().any() or (audit.gain > audit.oracle+TOL).any()
            or (audit.oracle > audit.relaxed_low+TOL).any()
            or (audit.high_gain > audit.high+TOL).any()
            or (audit.gain+audit.high_gain > audit.union_upper+TOL).any()
            or (out.union_lower > out.relaxed+TOL).any()):
        raise ArithmeticError("Inconsistent measured, feasible or relaxed gains")
    return out


def run(task, workers, check):
    protocol = read(ROOT/"protocol.json")
    if task not in protocol["tasks"] or workers < 1:
        raise ValueError("Unknown task or invalid worker count")
    folder = ROOT/task
    policy = folder/"policy_lock.json"
    evaluation = folder/"evaluation.json"
    scored = read(evaluation)
    if scored["policy_lock"] != sha(policy):
        raise ValueError("Evaluation does not match the policy lock")
    sources = sorted({s for s,_ in read("reports_online/protocol.json")["online"].values()})
    dependencies = [Path(p) for p in ("cross_ceiling.py","soft_ceiling.py","gain_ceiling.py",
                    "audit_rotation_bound.py","reports_cross/protocol.json","reports_online/protocol.json")]
    files = {p.as_posix():sha(p) for p in [policy,evaluation,*dependencies]}
    jobs, group_files = [], []
    for fold in read(policy)["folds"]:
        group_files.append(folder/fold/"groups.csv.gz")
        for seed in protocol["seeds"]:
            jobs.append((folder/fold/f"evaluation_{seed}.npz",check))
    for path in group_files + [p for p,_ in jobs]:
        digest = sha(path)
        if scored["files"].get(path.as_posix()) != digest:
            raise ValueError(f"Changed evaluation evidence: {path}")
        files[path.as_posix()] = digest
    if workers == 1:
        solved = list(map(solve,jobs))
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            solved = list(pool.map(solve,jobs))
    records = []
    for cert, rows in solved:
        files[cert.as_posix()] = sha(cert)
        records.extend(rows)
    groups = pd.concat([pd.read_csv(p) for p in group_files],ignore_index=True)
    out = merge_groups(pd.DataFrame(records),groups,sources)
    path = folder/"bounds.csv"
    if check:
        stored = pd.read_csv(path,float_precision="round_trip")
        pd.testing.assert_frame_equal(out,stored,check_exact=False,atol=1e-13,rtol=1e-12)
    else:
        out.to_csv(path,index=False)
    files[path.as_posix()] = sha(path)
    receipt = dict(source=sha(__file__), bins=BINS, input_count=len(jobs), channels_checked=len(out),
                   min_slack=float(out.min_slack.min()), max_orth_error=float(out.orth_error.max()),
                   files=files)
    lock = folder/"ceiling_check.json"
    if check:
        if read(lock) != receipt:
            raise ValueError("Changed ceiling receipt")
    else:
        write(lock,receipt)
    print(task, "verified" if check else "solved", len(out), flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task")
    parser.add_argument("--workers",type=int,default=1)
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    run(args.task,args.workers,args.check)
