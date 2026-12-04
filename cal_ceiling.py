"""Verify the 2024 scoring lock, then use the unchanged v2 oracle and certificate checks."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

from native import sha, write
from oci_study import read
from soft_ceiling import BINS, process, tables

ROOT = Path("reports_cal")


def locked_inputs():
    manifest = read(ROOT/"protocol.json")
    receipt = read(ROOT/"evaluation.json")
    if receipt["policy_lock"] != sha(ROOT/"policy_lock.json"):
        raise ValueError("Changed decision lock")
    files = {name:sha(ROOT/name) for name in ("protocol.json","evaluation.json","policy_lock.json")}
    expected = {}
    for month in manifest["months"]:
        path = ROOT/month/"windows.json"
        files[path.relative_to(ROOT).as_posix()] = sha(path)
        count = len(read(path)["evaluation"])
        if count:
            for seed in manifest["seeds"]:
                expected[ROOT/month/f"evaluation_{seed}.npz"] = count
    if not expected or set(ROOT.glob("????-??/evaluation_*.npz")) != set(expected):
        raise ValueError("Incomplete or unexpected month/seed matrices")
    for path in expected:
        digest = sha(path)
        if receipt["files"].get(path.as_posix()) != digest:
            raise ValueError(f"Changed evaluation matrix {path}")
        files[path.relative_to(ROOT).as_posix()] = digest
    return expected,files


def run(check,workers):
    expected,files = locked_inputs()
    records = []

    def collect(results):
        for cert,rows in results:
            path = cert.with_name("evaluation_"+cert.name.removeprefix("ceiling_"))
            if len(rows)!=42 or any(r["n"]!=expected[path] for r in rows):
                raise ValueError(f"Unexpected channel, decision or origin count for {path}")
            files[cert.relative_to(ROOT).as_posix()] = sha(cert)
            records.extend(rows)
            print(cert,"verified",flush=True)

    # Reuse existing certificates only after rechecking the input hash and numerical bounds.
    jobs = [(p,check or p.with_name(f"ceiling_{p.stem.split('_')[-1]}.npz").exists()) for p in expected]
    if workers==1:
        collect(map(process,jobs))
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            collect(pool.map(process,jobs))
    frames = tables(records)
    for name,frame in frames.items():
        path = ROOT/f"ceiling_{name}.csv"
        if check:
            stored = pd.read_csv(path,float_precision="round_trip")
            pd.testing.assert_frame_equal(frame,stored,check_exact=False,atol=1e-13,rtol=1e-12)
        else:
            frame.to_csv(path,index=False)
        files[path.name] = sha(path)
    channels = frames["channels"]
    result = dict(code=sha(__file__),
                  dependencies={f:sha(f) for f in ("soft_ceiling.py","gain_ceiling.py","audit_rotation_bound.py")},
                  bins=BINS,input_count=len(expected),min_slack=float(channels.min_slack.min()),
                  max_orth_error=float(channels.orth_error.max()),files=files)
    path = ROOT/"ceiling_check.json"
    if check:
        if result != read(path):
            raise ValueError("Certificate receipt mismatch")
    else:
        write(path,result)
    print(frames["summary"].to_string(index=False))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers",type=int,default=1)
    parser.add_argument("--check",action="store_true")
    args = parser.parse_args()
    run(args.check,args.workers)
