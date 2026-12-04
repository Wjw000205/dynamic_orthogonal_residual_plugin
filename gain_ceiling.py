"""Compute and independently verify hindsight gain bounds from locked monthly scores.

Read-only with respect to forecasting weights, plans and evaluation matrices.
All outputs describe policies allowed to choose actions after seeing a whole month.
"""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from audit_rotation_bound import envelope, feasible, score, sym
from native import sha, write
from oci_study import read


LOW_GROUPS = (0, 1, 2, 3, 8)
HIGH_GROUPS = (0, 8, 24, 88)
POOLS = {"ridge_low": 5, "low": 7}
VALUES = ["base", "lower", "upper", "fixed", "diagonal"]
SEED = 823911


def fixed_value(gains, edges):
    """Maximize the summed gain per contiguous group using one common action."""
    return sum(gains[:, left:right].sum(1).max() for left, right in zip(edges, edges[1:]))


def read_month(path):
    with np.load(path, allow_pickle=False) as data:
        low, high, base = (data[k].astype(np.float64) for k in ("low", "high", "base"))
        channels = data["channels"].astype(str).tolist()
        n = int(data["n"].item())
    if (low.shape != (21, 7, 8, 8) or high.shape != (21, 7, 88)
            or base.shape != (21,) or n <= 0 or len(set(channels)) != 21 or "rain (mm)" not in channels):
        raise ValueError(f"Unexpected monthly schema: {path}")
    if not all(np.isfinite(a).all() for a in (low, high, base)) or np.any(base < 0):
        raise ValueError(f"Invalid moments: {path}")
    if np.any(low[:, 0]) or np.any(high[:, 0]):
        raise ValueError("Action zero must turn correction off")
    np.testing.assert_allclose(low, low.swapaxes(-1, -2), atol=1e-11, rtol=1e-10)
    return sym(low), high, base, channels, n


def solve_low(d, cache, smaller=None):
    # Identical ridge forecasts give identical matrices across training seeds.
    # Use exact byte equality only. Seed the optimizer independently of traversal order.
    key = hashlib.sha256(d.tobytes()).digest()
    if key not in cache:
        rng = np.random.default_rng([SEED, int.from_bytes(key[:8], "little")])
        q, actions = feasible(d, rng)
        cache[key] = q, actions, envelope(d)
    q, actions, bound = cache[key]
    if smaller is not None:
        old_q = smaller[0]
        old_actions = np.diagonal(old_q.T @ d @ old_q, axis1=1, axis2=2).argmax(0)
        if score(d, old_q, old_actions) > score(d, q, actions):
            q, actions = old_q, old_actions
    return q, actions, bound


def make_certificate(path, low, high, cache):
    payload = {"input_sha": np.array(sha(path)), "high_actions": high.argmax(1)}
    previous = [None] * len(low)
    for pool, count in POOLS.items():
        previous = [solve_low(d[:count], cache, smaller)
                    for d, smaller in zip(low, previous)]
        for key, values in zip(("q", "actions", "bound"), zip(*previous)):
            payload[pool+"_"+key] = np.stack(values)
    return payload


def verify_low(d, q, actions, bound):
    """Check a supplied certificate directly, without running either solver."""
    if (q.shape != (8, 8) or bound.shape != (8, 8) or actions.shape != (8,)
            or actions.dtype.kind not in "iu" or actions.min() < 0 or actions.max() >= len(d)
            or not np.isfinite(q).all() or not np.isfinite(bound).all()):
        raise ValueError("Malformed low-frequency certificate")
    orth = float(np.max(np.abs(q.T @ q - np.eye(8))))
    if orth > 2e-11 or np.max(np.abs(bound-bound.T)) > 1e-12:
        raise ArithmeticError("Invalid orthogonal frame or asymmetric envelope")
    slack = float(np.linalg.eigvalsh(bound-d).min())
    if slack < 0:
        raise ArithmeticError("Envelope fails the positive semidefinite test")
    # Reconstruct each action's projector and accumulate tr(P_j D_j).
    lower = 0.
    for j, matrix in enumerate(d):
        group = q[:, actions == j]
        lower += np.trace((group @ group.T) @ matrix)
    diagonal = np.diagonal(d, axis1=1, axis2=2)
    fixed = fixed_value(diagonal, LOW_GROUPS)
    each = diagonal.max(0).sum()
    upper = np.trace(bound)
    if min(fixed, each-fixed, lower-each, upper-lower) < -2e-10:
        raise ArithmeticError("Contradiction between feasible policies and the upper bound")
    return dict(lower=lower, upper=upper, fixed=fixed, diagonal=each,
                min_slack=slack, orth_error=orth)


def verify_month(path, cert_path):
    low, high, base, channels, n = read_month(path)
    fold = path.parent.name
    seed = int(path.stem.split("_")[-1])
    rows = []
    with np.load(cert_path, allow_pickle=False) as cert:
        if cert["input_sha"].item() != sha(path):
            raise ValueError(f"Evaluation input changed: {path}")
        actions = cert["high_actions"]
        if actions.shape != (21, 88) or actions.dtype.kind not in "iu" or np.any(actions != high.argmax(1)):
            raise ValueError("Incorrect high-frequency assignments")
        for pool, count in POOLS.items():
            q, chosen, bound = (cert[pool+"_"+k] for k in ("q", "actions", "bound"))
            for i, channel in enumerate(channels):
                values = verify_low(low[i, :count], q[i], chosen[i], bound[i])
                row = dict(fold=fold, seed=seed, channel=channel, n=n, base=base[i], pool=pool, **values)
                rows.append(row)
                if pool == "low":
                    combined = dict(row, pool="full")
                    high_gain = high[i, actions[i], np.arange(88)].sum()
                    for key in ("lower", "upper", "diagonal"):
                        combined[key] += high_gain
                    combined["fixed"] += fixed_value(high[i], HIGH_GROUPS)
                    rows.append(combined)
    return rows


def aggregate(monthly, keys):
    """Origin weighting within seed, then equal seed weighting on this paired panel."""
    weighted = monthly[VALUES].mul(monthly.n, axis=0).assign(n=monthly.n)
    sums = weighted.groupby([monthly[k] for k in keys]).sum()
    out = sums[VALUES].div(sums.n, axis=0)
    counts = monthly.drop_duplicates([*keys, "fold"]).groupby(keys).n.sum()
    out["n"] = counts
    out["mse_min"] = out.base-out.upper
    out["mse_max"] = out.base-out.lower
    out["width"] = out.upper-out.lower
    return out.reset_index()


def tables(records):
    channels = pd.DataFrame(records)
    keys = ["fold", "seed", "pool", "channel"]
    if channels.duplicated(keys).any() or (channels.groupby("fold").n.nunique() != 1).any():
        raise ValueError("Duplicate channels or unequal within-month sample counts")
    if channels.groupby("seed").fold.nunique().min() != channels.fold.nunique():
        raise ValueError("Incomplete paired seed panel")
    for col in ("n", "base"):
        spread = channels.groupby(["fold", "channel"])[col].agg(["max", "min"])
        if (spread["max"]-spread["min"] > 1e-8).any():
            raise ValueError(f"Seed mismatch: {col}")
    scopes = pd.concat([channels.assign(scope="all"),
                        channels[channels.channel != "rain (mm)"].assign(scope="no_rain")])
    monthly = scopes.groupby(["fold","seed","scope","pool","n"],as_index=False)[VALUES].mean()
    return {"channels":channels, "monthly":monthly,
            "by_seed":aggregate(monthly,["seed","scope","pool"]),
            "summary":aggregate(monthly,["scope","pool"])}


def run(root, check):
    paths = sorted(root.glob("????-??/evaluation_*.npz"))
    if not paths:
        raise FileNotFoundError("No monthly evaluation matrices found")
    cache, rows, files = {}, [], {}
    expected = {}
    protocol_path = root/"protocol.json"
    if protocol_path.exists():
        protocol = read(protocol_path)
        files[protocol_path.name] = sha(protocol_path)
        for fold in protocol["months"]:
            windows = root/fold/"windows.json"
            files[windows.relative_to(root).as_posix()] = sha(windows)
            n = len(read(windows)["evaluation"])
            if n:
                for seed in protocol["seeds"]:
                    expected[root/fold/f"evaluation_{seed}.npz"] = n
        if set(paths) != set(expected):
            raise ValueError("The scored months or seeds differ from the locked panel")
        receipt = read(root/"evaluation.json")
        if receipt["policy_lock"] != sha(root/"policy_lock.json"):
            raise ValueError("Policy lock changed after scoring")
        files["evaluation.json"] = sha(root/"evaluation.json")
        for path in paths:
            key = (Path("reports_gain")/path.relative_to(root)).as_posix()
            if receipt["files"].get(key) != sha(path):
                raise ValueError(f"Scored matrix identity mismatch: {path}")
    for path in paths:
        cert = path.with_name("ceiling_"+path.name.removeprefix("evaluation_"))
        if not check:
            low, high, _, _, _ = read_month(path)
            payload = make_certificate(path,low,high,cache)
            np.savez_compressed(cert, **payload)
        month = verify_month(path,cert)
        if expected and month[0]["n"] != expected[path]:
            raise ValueError(f"Evaluation origin count differs from the locked windows: {path}")
        rows.extend(month)
        files[path.relative_to(root).as_posix()] = sha(path)
        files[cert.relative_to(root).as_posix()] = sha(cert)
        print(path.parent.name, path.stem, "verified", flush=True)
    frames = tables(rows)
    for name,frame in frames.items():
        path = root/("ceiling_"+name+".csv")
        if check:
            pd.testing.assert_frame_equal(frame,pd.read_csv(path,float_precision="round_trip"),
                                          check_exact=False,atol=1e-13,rtol=1e-12)
        else:
            frame.to_csv(path,index=False)
        files[path.name] = sha(path)
    chan = frames["channels"]
    receipt = dict(code=sha(__file__), solver=sha("audit_rotation_bound.py"), seed=SEED,
                   input_count=len(paths), min_slack=float(chan.min_slack.min()),
                   max_orth_error=float(chan.orth_error.max()), files=files)
    path = root/"ceiling_check.json"
    if check:
        if receipt != read(path):
            raise ValueError("Ceiling receipt mismatch")
    else:
        write(path,receipt)
    print(frames["summary"].to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=Path("reports_gain"))
    parser.add_argument("--check",action="store_true",help="Recheck saved certificates and tables")
    args = parser.parse_args()
    with threadpool_limits(limits=1,user_api="blas"):
        run(args.root,args.check)
