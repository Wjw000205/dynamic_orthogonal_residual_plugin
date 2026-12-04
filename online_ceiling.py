"""Post-score diagnostics for 2025. Monthly oracles do not bound time-varying policies."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from native import sha, write
from oci_study import read
from soft_ceiling import BINS, process, tables

ROOT = Path("reports_online")


def locked_inputs():
    plan = read(ROOT / "protocol.json")
    receipt = read(ROOT / "evaluation.json")
    if receipt["policy_lock"] != sha(ROOT / "policy_lock.json"):
        raise ValueError("Changed decision lock")
    files = {key: sha(ROOT / key) for key in ("protocol.json", "evaluation.json", "policy_lock.json")}
    expected = {}
    for month in plan["months"]:
        path = ROOT / month / "windows.json"
        files[path.relative_to(ROOT).as_posix()] = sha(path)
        count = len(read(path)["evaluation"])
        if count:
            for seed in plan["seeds"]:
                expected[ROOT / month / f"evaluation_{seed}.npz"] = count
    if not expected or set(ROOT.glob("????-??/evaluation_*.npz")) != set(expected):
        raise ValueError("Incomplete or unexpected month/seed matrices")
    for path in expected:
        digest = sha(path)
        if receipt["files"].get(path.as_posix()) != digest:
            raise ValueError(f"Changed evaluation matrix {path}")
        files[path.relative_to(ROOT).as_posix()] = digest
    return expected, files


def relaxed_rows(path, rows):
    """Audit the scorer's two pointwise bounds against the feasible monthly actions."""
    panel = pd.DataFrame([r for r in rows if r["pool"] == "soft"])
    with np.load(path, allow_pickle=False) as data:
        if panel.channel.tolist() != data["channels"].astype(str).tolist():
            raise ValueError(f"Channel order mismatch in {path}")
        for key in ("relaxed", "relaxed_low"):
            values = data[key]
            if values.shape != (21,) or not np.isfinite(values).all():
                raise ValueError(f"Invalid {key} in {path}")
            panel[key] = values.astype(float)
    # In the low band the relaxation may predict the exact residual. In the high
    # band it picks one expert and continuous strength for each origin/coordinate.
    panel["relaxed_high"] = panel.relaxed - panel.relaxed_low
    slack = np.stack([panel.base - panel.relaxed,
                      panel.relaxed_low - (panel.lower - panel.high),
                      panel.relaxed_high - panel.high])
    if slack.min() < -2e-9:
        raise ArithmeticError(f"Pointwise bound contradicts base energy or feasible monthly gain in {path}")
    return panel[["fold", "seed", "channel", "n", "base", "relaxed", "relaxed_low", "relaxed_high"]]


def relaxed_tables(channels):
    """Average targets, weight by origins, and count paired origins only once across seeds."""
    by_channel = channels.groupby(["fold", "channel"]).relaxed_low
    if (by_channel.max() - by_channel.min()).max() > 2e-9:
        raise ValueError("Low residual energy changed across seeds")
    scoped = pd.concat([channels.assign(scope="all"),
                        channels[channels.channel != "rain (mm)"].assign(scope="no_rain")])
    values = ["base", "relaxed", "relaxed_low", "relaxed_high"]
    monthly = scoped.groupby(["fold", "seed", "scope", "n"], as_index=False)[values].mean()
    weighted = monthly.assign(total=monthly.relaxed * monthly.n)
    seeds = weighted.groupby(["seed", "scope"], as_index=False)[["total", "n"]].sum()
    if seeds.n.nunique() != 1:
        raise ValueError("Unequal paired origin counts")
    seeds["relaxed"] = seeds.total / seeds.n
    seeds = seeds[["seed", "scope", "relaxed", "n"]]
    summary = seeds.groupby("scope", as_index=False).agg(relaxed=("relaxed", "mean"), n=("n", "first"))
    return dict(channels=channels, monthly=monthly, by_seed=seeds, summary=summary)


def run(check, workers):
    expected, files = locked_inputs()
    records, relaxed = [], []

    def collect(results):
        for cert, rows in results:
            path = cert.with_name("evaluation_" + cert.name.removeprefix("ceiling_"))
            if len(rows) != 42 or any(r["n"] != expected[path] for r in rows):
                raise ValueError(f"Unexpected channel, decision or origin count for {path}")
            files[cert.relative_to(ROOT).as_posix()] = sha(cert)
            records.extend(rows)
            relaxed.append(relaxed_rows(path, rows))
            print(cert, "verified", flush=True)

    jobs = [(p, check or p.with_name(f"ceiling_{p.stem.split('_')[-1]}.npz").exists()) for p in expected]
    if workers == 1:
        collect(map(process, jobs))
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            collect(pool.map(process, jobs))
    monthly = tables(records)
    pointwise = relaxed_tables(pd.concat(relaxed, ignore_index=True))
    for prefix, frames in (("ceiling", monthly), ("relaxed", pointwise)):
        for name, frame in frames.items():
            path = ROOT / f"{prefix}_{name}.csv"
            if check:
                stored = pd.read_csv(path, float_precision="round_trip")
                pd.testing.assert_frame_equal(frame, stored, check_exact=False, atol=1e-13, rtol=1e-12)
            else:
                frame.to_csv(path, index=False)
            files[path.name] = sha(path)
    channels = monthly["channels"]
    result = dict(code=sha(__file__),
                  dependencies={f: sha(f) for f in ("soft_ceiling.py", "gain_ceiling.py", "audit_rotation_bound.py")},
                  bins=BINS, input_count=len(expected), min_slack=float(channels.min_slack.min()),
                  max_orth_error=float(channels.orth_error.max()), files=files)
    path = ROOT / "ceiling_check.json"
    if check:
        if result != read(path):
            raise ValueError("Certificate receipt mismatch")
    else:
        write(path, result)
    print(monthly["summary"].to_string(index=False))
    print(pointwise["summary"].to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    run(args.check, args.workers)
