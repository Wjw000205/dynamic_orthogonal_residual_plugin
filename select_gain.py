"""Fit routed-by-month partitions using pre-month periods. No evaluation scores here."""
import gzip
import json
import time

import numpy as np
import torch
from threadpoolctl import threadpool_limits

import gain_heads
from gain_data import PLAN,ROOT,Timeline
from gain_runtime import VERSION,Maps,bundle_from,read_plans
from gain_policy import moments,channel_plans
from native import sha,write
from oci_study import DEVICE,read
from orthogonal_bands import cosine_basis
from train_gain import verify
from weather_roll_data import locked


@torch.inference_mode()
def evidence(t,ids,experts):
    low=np.zeros((21,7,8,8))
    high=np.zeros((21,7,88))
    u=cosine_basis(96,device=DEVICE)
    for i in range(0,len(ids),48):
        x,b,y=t.batch(ids[i:i+48])
        a=(y.double()-b).mT@u
        d,h=moments(a,experts(x,b))
        low+=d.cpu().numpy()*len(x)/len(ids)
        high+=h.cpu().numpy()*len(x)/len(ids)
    return low,high


def select(t,fold,seed,windows,code):
    folder=ROOT/fold/str(seed)
    path=folder/"plans.json.gz"
    stats=folder/"selection.json"
    matrix=folder/"calibration.npz"
    r=read(folder/"fit.json")
    inputs=dict(code=code,training=sha(ROOT/"training_lock.json"),fit=sha(folder/"fit.json"))
    if stats.exists():
        old=read(stats)
        assert old["inputs"]==inputs and old["plans"]==sha(path) and old["calibration"]==sha(matrix)
        return path,stats,matrix
    start=time.perf_counter()
    model=gain_heads.load(bundle_from(folder,r),DEVICE)
    lows,highs=map(np.stack,zip(*(evidence(t,windows[k],model) for k in ["p0","p1","p2","p3","legacy"])))
    np.savez_compressed(matrix,low=lows,high=highs)
    rng=np.random.default_rng(152203)
    targets=[channel_plans(lows[:4,c],highs[:4,c],lows[4,c],highs[4,c],rng) for c in range(21)]
    plans={arm:[target[arm] for target in targets] for arm in targets[0]}
    manifest=dict(version=VERSION,fold=fold,seed=seed,channels=t.channels,actions=list(gain_heads.NAMES),
                  scale="original Weather DLinear train-standardized",base=t.identity["base_checkpoint"],
                  heads_sha=r["heads_sha"],ridge_sha=r["ridge_sha"],plans=plans)
    path.write_bytes(gzip.compress(json.dumps(manifest,separators=(",",":"),allow_nan=False).encode(),mtime=0))
    Maps(read_plans(folder)["plans"],"cpu")
    write(stats,dict(inputs=inputs,plans=sha(path),calibration=sha(matrix),
                     support={k:len(v) for k,v in windows.items()},seconds=time.perf_counter()-start))
    return path,stats,matrix


def main():
    t=Timeline()
    lock=ROOT/"training_lock.json"
    verify(lock)
    code={p:sha(p) for p in ("select_gain.py","gain_runtime.py","gain_policy.py","audit_rotation_bound.py")}
    files={**code,lock.as_posix():sha(lock)}
    with threadpool_limits(limits=1,user_api="blas"):
        for fold in PLAN["months"]:
            windows=t.windows(fold)
            for seed in PLAN["seeds"]:
                for p in select(t,fold,seed,windows,code):
                    files[p.as_posix()]=sha(p)
            print(fold,"selected",flush=True)
    locked(ROOT/"policy_lock.json",dict(files=files))


if __name__=="__main__":
    main()
