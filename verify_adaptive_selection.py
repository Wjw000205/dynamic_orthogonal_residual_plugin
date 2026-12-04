"""Recompute the locked partitions, expert assignments and gates from archived past windows."""
import numpy as np

from adaptive_data import OUT, PLAN
from adaptive_policy import choose_policies
from oci_study import read
from replay_adaptive import Archive
from select_adaptive import calibration, models, pooled_controls, verify


def main():
    verify(OUT/"training_lock.json")
    verify(OUT/"policy_lock.json")
    t = Archive()
    for path in sorted(OUT.glob("2021-*/windows.json")):
        fold = path.parent.name
        start = int(np.datetime64(read(path)["bounds"][2],"s").astype("int64")//600)
        sel,gate = [t.indices(fold,k) for k in ("select","gate")]
        for seed in PLAN["seeds"]:
            root = OUT/fold/str(seed)
            anchor,nets = models(root,seed,t)
            gs,vs,base = calibration(t,sel,anchor,nets)
            for key,gain in vs.items():
                np.testing.assert_allclose(base-gain.sum(1).mean(),read(root/(key+".json"))["select"],
                                           rtol=0,atol=2e-6)
            gg,vg,_ = calibration(t,gate,anchor,nets)
            plans = choose_policies(gs,vs,gg,vg,t.ticks[gate],start)
            pooled_controls(plans,gg,vg,t.ticks[gate],start)
            if plans != read(root/"plans.json")["policies"]:
                raise ValueError(f"Plan or numerical calibration evidence differs at {root}")
            print(fold,seed,len(plans),"plans and evidence identical")


if __name__=="__main__":
    main()
