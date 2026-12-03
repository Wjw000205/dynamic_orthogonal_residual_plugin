"""Rebuild the deployable gain policy from already-frozen candidates, replay on independent final windows."""
import json
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from mechanism_v03 import materialize,router_study,predict,OUT
from native import write
from study_v02 import SEEDS


def main():
    old=json.loads((OUT/"mechanism_results.json").read_text())
    report=[]
    for seed in SEEDS:
        assert (OUT/"synthetic"/str(seed)/"original_identity.pt").exists()
        p,data,_,_,bank,support,_=materialize(seed)
        deployed=router_study(seed,p,bank,support)
        m=predict(p.experts,data["test"][0])
        original=((m-data["test"][4][:,None])**2).mean((0,2))
        for row in deployed:
            ref=next(z for z in old if z["stage"]=="D" and z["seed"]==seed and z["method"]==row["method"])
            assert row["actions"]==ref["actions"] and abs(row["mse"]-ref["mse"])<5e-6
        report.append(dict(seed=seed,policies=deployed,original_trained_head_signal_errors=original.tolist()))
    write(OUT/"gain_router_parity.json",report)

if __name__=="__main__":
    torch.set_num_threads(2)
    with threadpool_limits(limits=1):main()
