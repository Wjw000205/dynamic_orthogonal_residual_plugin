"""Read-only checks of chronology, checkpoint bindings, paired ablations and saved traces."""
import argparse
import math
import numpy as np
import torch
from threadpoolctl import threadpool_limits

from blend_data import Data,ROOT,TASKS,SEEDS
from blend_runtime import compile_groups
from gain_runtime import read_plans
from native import sha
from oci_study import read
from online_policy import H,settled
from select_blend import select
from train_gain import verify


def check(p,d):
    if sha(p)!=d:
        raise ValueError("Changed file "+str(p))


def close(x,y):
    if isinstance(x,dict):
        if x.keys()!=y.keys():
            raise ValueError("Different plan fields")
        for k in x:
            close(x[k],y[k])
    elif isinstance(x,list):
        if len(x)!=len(y):
            raise ValueError("Different array lengths")
        for a,b in zip(x,y):
            close(a,b)
    elif isinstance(x,float):
        if not math.isclose(x,y,abs_tol=1e-11,rel_tol=1e-9):
            raise ValueError("Different numeric plan field")
    elif x!=y:
        raise ValueError("Different decision")


def compare(m):
    arrays={k:compile_groups(t) for k,t in m["plans"].items()}
    for a,b in (("adaptive","blend_only"),("match_only","blend"),("always","blend"),
                ("static","blend"),("constant","blend")):
        for x,y in zip(arrays[a][:3],arrays[b][:3]):
            np.testing.assert_array_equal(x,y)
    for a,b in (("blend","adaptive"),("fixed_blend","fixed"),("blend","ridge_blend"),("blend","unscreened")):
        np.testing.assert_array_equal(arrays[a][0],arrays[b][0])
    owner=arrays["band_blend"][0]
    if (owner[:,31]==owner[:,32]).any():
        raise ValueError("High band not isolated")
    for arm in ("blend","blend_only","fixed_blend","ridge_blend","band_blend","unscreened"):
        _,j,_,w=arrays[arm]
        if np.any((j!=0)&((w<=0)|(w>=1))):
            raise ValueError("Noncontinuous update")
    for target in m["plans"]["blend"]:
        for g in target["groups"]:
            if g["action"]>=5 and not g["neural_pass"][g["action"]-5]:
                raise ValueError("Ineligible neural expert")


def task_check(task,rebuild,plans_only):
    data=Data(task)
    root=data.root
    for k in ["training","policy"]:
        verify(root/(k+"_lock.json"))
    if not plans_only:
        verify(root/"controls.json")
        ev=verify(root/"evaluation.json")
        check(root/"policy_lock.json",ev["policy_lock"])
        check("score_blend.py",ev["source"])
        extra=ROOT/"targeted"/task
        verify(extra/"policy_lock.json")
        verify(extra/"evaluation.json")
    history=[]
    count=0
    for f,w in data.blocks.items():
        if f in data.folds:
            ticks=np.asarray(w["evaluation"],dtype=np.int64)
            begin=min(w["p2"]+w["p3"],default=ticks[0])
            for seed in SEEDS:
                folder=root/f/str(seed)
                prior=[root/h/str(seed)/"calibration.npz" for h in reversed(history[-3:])]
                r=read(folder/"selection.json")
                check(folder/"plans.json.gz",r["plans"])
                if list(r["inputs"]["prior"])!=[p.as_posix() for p in prior]:
                    raise ValueError("History order changed")
                for older in prior:
                    check(older,r["inputs"]["prior"][older.as_posix()])
                    hw=data.blocks[older.parent.parent.name]
                    if max(hw["p0"]+hw["p1"]+hw["p2"]+hw["p3"])+H>begin:
                        raise ValueError("Historical labels overlap current forward evaluation")
                m=read_plans(folder)
                compare(m)
                if rebuild:
                    close(m,select(data,f,seed,prior))
                if not plans_only:
                    with np.load(folder/"trace.npz") as tr:
                        ix=np.searchsorted(ticks,tr["ticks"])
                        np.testing.assert_array_equal(ticks[ix],tr["ticks"])
                        np.testing.assert_allclose(settled(ticks,np.ones(len(ticks)))[ix],tr["mass"],atol=1e-12)
                        for arm in ("blend","fixed_blend"):
                            _,_,p,_=compile_groups(m["plans"][arm])
                            cold=tr[arm][tr["mass"]==0]
                            np.testing.assert_allclose(cold,np.broadcast_to(p,cold.shape),atol=1e-12)
                    z=read_plans(extra/f/str(seed))
                    for a,b in (("targeted","blend_only"),("fixed_targeted","fixed")):
                        p=compile_groups(m["plans"][b])
                        q=compile_groups(z["plans"][a])
                        np.testing.assert_array_equal(p[0],q[0])
                        np.testing.assert_array_equal(p[1][p[1]<5],q[1][p[1]<5])
                count+=1
        history.append(f)
    print(task,count,"plans verified",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rebuild",action="store_true",help="Regenerate all primary decisions from pre-evaluation evidence")
    parser.add_argument("--plans-only",action="store_true")
    parser.add_argument("tasks",nargs="*")
    args=parser.parse_args()
    torch.set_num_threads(1)
    with threadpool_limits(limits=1,user_api="blas"):
        for task in args.tasks or TASKS:
            if task not in TASKS:
                parser.error("Unknown task")
            task_check(task,args.rebuild,args.plans_only)
    if not args.tasks and not args.plans_only:
        for path,src in [(ROOT/"summary_lock.json","summarize_blend.py"),(ROOT/"diagnosis_lock.json","diagnose_blend.py"),
                         (ROOT/"targeted/summary_lock.json","summarize_targeted.py")]:
            check(src,verify(path)["source"])
        rt=verify(ROOT/"runtime_check.json")
        for p,d in rt["sources"].items():
            check(p,d)
        print("Summary, diagnosis, follow-up and replay receipts checked. Runtime status:",rt["status"])
