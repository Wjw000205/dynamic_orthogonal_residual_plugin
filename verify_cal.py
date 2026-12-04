"""Read-only integrity and chronology checks. Run cal_ceiling.py --check for the numerical certificates."""
from pathlib import Path

from native import sha
from summarize_cal import ROOT, PLAN, read, verify


def check(path, digest):
    if sha(path) != digest:
        raise ValueError(f"Digest mismatch: {path}")


def main():
    records = {k: verify(ROOT/(k+".json")) for k in
               ("training_lock","calibrator_lock","policy_lock","evaluation","summary_lock","capture_lock","tables_lock")}
    for name, script, deps in [
        ("evaluation","score_cal",dict(policy_lock="policy_lock")),
        ("summary_lock","summarize_cal",dict(evaluation="evaluation")),
        ("capture_lock","capture_cal",dict(summary="summary_lock",certificate="ceiling_check")),
        ("tables_lock","report_cal",dict(capture="capture_lock"))]:
        check(script+".py",records[name]["source"])
        for key, dep in deps.items():
            check(ROOT/(dep+".json"),records[name][key])
    check("score_soft.py",records["evaluation"]["breakdown"])
    cert = read(ROOT/"ceiling_check.json")
    check("cal_ceiling.py",cert["code"])
    for p,d in cert["files"].items():
        check(ROOT/p,d)
    runtime = read(ROOT/"runtime_check.json")
    check(ROOT/"policy_lock.json",runtime["policy_lock"])
    for sources in (cert["dependencies"],runtime["code"]):
        for p,d in sources.items():
            check(p,d)
    for p,d in read(ROOT/"timeline.json")["data"].items():
        check(ROOT/"data"/p,d)
    receipt = read(ROOT/"data/source_receipt.json")
    check("prepare_cal_weather.py",receipt["preparation_code"])
    check("reports_oci_v2/banks/weather_DLinear_96.pt",read(ROOT/"timeline.json")["bank"])
    check(ROOT/"data/source/mpi_roof_2024.zip",receipt["archive_sources"]["2024"]["sha256"])
    check(Path("reports_adaptive/data/dlinear.pth"),read(ROOT/"timeline.json")["base_checkpoint"])
    months = PLAN["warm"] + PLAN["months"]
    last = max(read(Path("reports_soft/2023-12/windows.json"))["evaluation"]) + 95
    total = 0
    for i, month in enumerate(months[3:],3):
        folder = ROOT/month
        windows = read(folder/"windows.json")
        periods = [windows[k] for k in ("fit","p0","p1","p2","p3","evaluation") if windows[k]]
        if (min(windows["evaluation"]) <= last or
            any(max(a)+95 >= min(b) for a,b in zip(periods,periods[1:]))):
            raise ValueError("Unexpected label overlap "+month)
        last = max(windows["evaluation"])+95
        total += len(windows["evaluation"])
        for seed in PLAN["seeds"]:
            inputs = read(folder/str(seed)/"selection.json")["inputs"]
            check(ROOT/"training_lock.json",inputs["training"])
            check(ROOT/"calibrator_lock.json",inputs["calibrator"])
            prior = inputs["prior"]
            expected = {(Path("reports_soft" if m in PLAN["warm"] else ROOT)/m/str(seed)/"calibration.npz").as_posix()
                        for m in months[i-3:i]}
            if set(prior) != expected:
                raise ValueError("Unexpected source period")
            for p,d in prior.items():
                check(p,d)
    print("Verified training, calibration, policy, scores, numerical receipt, runtime and report tables.")
    print(len(PLAN["months"]), "months,", len(PLAN["seeds"]), "seeds,", total, "distinct evaluation origins")


if __name__ == "__main__":
    main()
