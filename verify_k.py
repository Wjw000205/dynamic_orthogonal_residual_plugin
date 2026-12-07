"""Read-only chronology, artifact and variable-K plan checks."""
import argparse
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from fit_calibration import matrix
from gain_runtime import read_plans
from k_data import ROOT,TASKS,SEEDS
from k_policy import structures
from k_runtime import compile_groups
from native import sha
from oci_study import read
from online_policy import H,settled
from train_gain import verify


def check(p,d):
    if sha(p)!=d:
        raise ValueError("Digest mismatch: "+str(p))


def verify_task(task,rebuild):
    root=ROOT/task
    verify(root/"training_lock.json")
    lock=verify(root/"policy_lock.json")
    ev=verify(root/"evaluation.json")
    check(root/"policy_lock.json",ev["policy_lock"])
    check("score_k.py",ev["source"])
    verify(root/"controls.json")
    protocol=read(ROOT/"protocol.json")
    earlier=[]
    last=-np.inf
    count=0
    folders=sorted((p.parent for p in root.glob("*/windows.json")),key=lambda p:read(p/"windows.json")["start"])
    for f in folders:
        w=read(f/"windows.json")
        if f.name in lock["folds"]:
            spans=[w[k] for k in ("fit","p0","p1","p2","p3","evaluation") if w[k]]
            if any(max(a)+H>min(b) for a,b in zip(spans,spans[1:])):
                raise ValueError("Current fit, calibration or evaluation overlap")
            ticks=np.array(w["evaluation"],dtype=np.int64)
            if ticks[0]<last or ticks[0]<w["start"] or ticks[-1]+H>w["end"]:
                raise ValueError("Unexpected evaluation clock")
            last=ticks[-1]+H
            for seed in SEEDS:
                sub=f/str(seed)
                r=read(sub/"selection.json")
                previous=[p/str(seed)/"calibration.npz" for p in reversed(earlier[-3:])]
                if list(r["inputs"]["prior"])!=[p.as_posix() for p in previous]:
                    raise ValueError("Wrong historical evidence order")
                for p in previous:
                    check(p,r["inputs"]["prior"][p.as_posix()])
                    window=read(p.parent.parent/"windows.json")
                    if max(window["p0"]+window["p1"]+window["p2"]+window["p3"])+H>min(w["p2"]+w["p3"]):
                        raise ValueError("Historical evidence crosses gate validation")
                m=read_plans(sub)
                if (m["task"],m["fold"],m["seed"],list(m["plans"]))!=(task,f.name,seed,protocol["arms"]):
                    raise ValueError("Changed plan binding")
                for arm,plans in m["plans"].items():
                    compile_groups(plans)
                if rebuild:
                    current=matrix(sub/"calibration.npz")
                    prior=[matrix(p) for p in previous]
                    for c in range(len(m["channels"])):
                        for arm,expected in structures(current,prior,c).items():
                            actual=m["plans"][arm][c]
                            if len(actual["groups"])!=len(expected["groups"]):
                                raise ValueError("Changed K")
                            for a,b in zip(actual["groups"],expected["groups"]):
                                for key in ("cols","action","gate_prior","alpha"):
                                    if a[key]!=b[key]:
                                        raise ValueError("Pre-evaluation reconstruction mismatch")
                with np.load(sub/"trace.npz") as trace:
                    mass=settled(ticks,np.ones(len(ticks)))
                    ix=np.searchsorted(ticks,trace["ticks"])
                    np.testing.assert_array_equal(ticks[ix],trace["ticks"])
                    np.testing.assert_allclose(mass[ix],trace["mass"],atol=1e-12)
                    for arm in ("adaptive","ridge"):
                        _,_,alpha,online=compile_groups(m["plans"][arm])
                        frozen=(mass[ix,None,None]==0)|(~online[None])
                        np.testing.assert_allclose(trace[arm][frozen],np.broadcast_to(alpha,frozen.shape)[frozen],atol=1e-12)
                count+=1
        earlier.append(f)
    print(task,count,"plans verified",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rebuild",action="store_true",help="Recompute cuts, expert IDs and both initial scales")
    parser.add_argument("tasks",nargs="*")
    args=parser.parse_args()
    with threadpool_limits(limits=1,user_api="blas"):
        for task in args.tasks or TASKS:
            if task not in TASKS:
                parser.error("Unknown task")
            verify_task(task,args.rebuild)
    if not args.tasks:
        for name in ("summary","diagnosis","gate_sensitivity"):
            verify(ROOT/(name+"_lock.json"))
        check("diagnose_k.py",read(ROOT/"diagnosis_lock.json")["source"])
        check("audit_k_gate.py",read(ROOT/"gate_sensitivity_lock.json")["source"])
        runtime=verify(ROOT/"runtime_check.json")
        for p,d in runtime["sources"].items():
            check(p,d)
        if runtime["risk_checks"]!="passed" or runtime["same_raw_checks"]!="passed":
            raise ValueError("Streaming replay failure")
        print("Summary, diagnosis and replay files verified. Runtime status:",runtime["status"])
        print("Cross-device alpha exceptions:",runtime["alpha_exceptions"])
        extra=ROOT/"persistence"
        for task in TASKS:
            verify(extra/task/"policy_lock.json")
            verify(extra/task/"evaluation.json")
        check("summarize_persistent_k.py",verify(extra/"summary_lock.json")["source"])
        print("Exploratory persistence artifacts verified.")
