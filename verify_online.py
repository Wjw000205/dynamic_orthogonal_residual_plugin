"""Read-only binding, timeline and score checks for the 2025 online experiment."""
from pathlib import Path

import numpy as np
import pandas as pd

from native import sha
from oci_study import read
from online_data import ROOT, DEV, PLAN
from online_runtime import ONLINE, VERSION
from online_policy import CONFIG, H, settled
from gain_runtime import read_plans
from train_gain import verify


def check(path,digest):
    if sha(path)!=digest:
        raise ValueError("Changed file "+str(path))


def main():
    if VERSION!=PLAN["version"] or {a:list(v) for a,v in ONLINE.items()}!=PLAN["online"]:
        raise ValueError("Runtime arms changed")
    locks={k:verify(ROOT/(k+".json")) for k in
           ["training_lock","policy_lock","evaluation","summary_lock","capture_lock","tables_lock"]}
    verify(DEV/"calibrator_lock.json")
    for name,script,deps in [
        ("evaluation","score_online",dict(policy_lock="policy_lock")),
        ("summary_lock","summarize_online",dict(evaluation="evaluation")),
        ("capture_lock","capture_online",dict(summary="summary_lock",certificate="ceiling_check")),
        ("tables_lock","report_online",dict(capture="capture_lock"))]:
        check(script+".py",locks[name]["source"])
        for k,dep in deps.items():
            check(ROOT/(dep+".json"),locks[name][k])
    cert=read(ROOT/"ceiling_check.json")
    check("online_ceiling.py",cert["code"])
    for p,d in cert["files"].items():
        check(ROOT/p,d)
    runtime=read(ROOT/"runtime_check.json")
    if runtime["status"]!="passed":
        raise ValueError("Missing chronological replay")
    for files in (cert["dependencies"],runtime["files"],runtime["sources"]):
        for p,d in files.items():
            check(p.replace(chr(92),"/"),d)
    timeline=read(ROOT/"timeline.json")
    for p,d in timeline["data"].items():
        check(ROOT/"data"/p,d)
    receipt=read(ROOT/"data/source_receipt.json")
    check("prepare_online_weather.py",receipt["preparation_code"])
    check(ROOT/"data/source/mpi_roof_2025.zip",receipt["archive_sources"]["2025"]["sha256"])
    check(ROOT/"data/window_support.csv",receipt["support_sha256"])
    check("reports_adaptive/data/dlinear.pth",timeline["base_checkpoint"])
    check("reports_oci_v2/banks/weather_DLinear_96.pt",timeline["bank"])
    months=PLAN["warm"]+PLAN["months"]
    last=max(read(DEV/"2024-12/windows.json")["evaluation"])+H-1
    total=0
    for i,month in enumerate(months[3:],3):
        folder=ROOT/month
        windows=read(folder/"windows.json")
        periods=[windows[k] for k in ("fit","p0","p1","p2","p3","evaluation") if windows[k]]
        ticks=np.asarray(windows["evaluation"])
        if ticks.min()<=last or any(max(a)+H>min(b) for a,b in zip(periods,periods[1:])):
            raise ValueError("Unexpected label overlap "+month)
        last=ticks.max()+H-1
        total+=len(ticks)
        mass=settled(ticks,np.ones(len(ticks)))
        for seed in PLAN["seeds"]:
            sub=folder/str(seed)
            inputs=read(sub/"selection.json")["inputs"]
            check(ROOT/"training_lock.json",inputs["training"])
            check(DEV/"calibrator_lock.json",inputs["calibrator"])
            expected={((DEV if m in PLAN["warm"] else ROOT)/m/str(seed)/"calibration.npz").as_posix()
                      for m in months[i-3:i]}
            if set(inputs["prior"])!=expected:
                raise ValueError("Wrong historical periods")
            plans=read_plans(sub)
            if plans["online_config"]!=CONFIG or list(plans["plans"])!=PLAN["static"]:
                raise ValueError("Changed initial policy")
            with np.load(sub/"trace.npz") as tr:
                ix=np.searchsorted(ticks,tr["ticks"])
                np.testing.assert_array_equal(ticks[ix],tr["ticks"])
                np.testing.assert_allclose(mass[ix],tr["mass"],atol=1e-13)
                for name,(source,_) in ONLINE.items():
                    np.testing.assert_allclose(tr[name][mass[ix]==0],tr[source][mass[ix]==0],atol=1e-13)
    results=pd.read_csv(ROOT/"capture_summary.csv")
    if not (results.n_origins==total).all():
        raise ValueError("Wrong denominator")
    print("Verified all locks, sources, replay, time boundaries, prior months and cold starts.")
    print(len(PLAN["months"]),"months,",len(PLAN["seeds"]),"seeds,",total,"distinct origins")


if __name__=="__main__":
    main()
