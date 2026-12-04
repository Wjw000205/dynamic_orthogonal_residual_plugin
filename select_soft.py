"""Compute only out-of-fit historical moments. Lock every forecast policy before scoring."""
import gzip
import json
import time

import numpy as np
import torch
from threadpoolctl import threadpool_limits

import gain_heads
from gain_runtime import bundle_from,read_plans
from native import sha,write
from oci_study import DEVICE,read
from orthogonal_bands import cosine_basis
from soft_data import ROOT,OLD,PLAN,Timeline
from soft_policy import FIELDS,plans,statistics,support,history
from soft_runtime import VERSION,Maps
from train_gain import verify
from weather_roll_data import locked


@torch.inference_mode()
def evidence(t,windows,experts):
    u=cosine_basis(96,device=DEVICE)
    shapes=[(21,7,8,8),(21,7,88)]*2
    keys=["p0","p1","p2","p3","legacy"]
    data={k:np.zeros((len(keys),*shape)) for k,shape in zip(FIELDS,shapes)}
    data["support"]=np.array([support(t.ticks[windows[k]]) for k in keys])
    for j,key in enumerate(keys):
        ids=windows[key]
        for i in range(0,len(ids),48):
            x,b,y=t.batch(ids[i:i+48])[:3]
            a=(y.double()-b).mT@u
            for k,v in zip(FIELDS,statistics(a,experts(x,b))):
                data[k][j]+=v.cpu().numpy()*len(x)/len(ids)
    return data


def main():
    torch.set_num_threads(1)
    lock=ROOT/"training_lock.json"
    verify(lock)
    t=Timeline()
    code={p:sha(p) for p in ("select_soft.py","soft_runtime.py","soft_policy.py","gain_runtime.py",
                               "gain_policy.py","audit_rotation_bound.py")}
    files={**code,lock.as_posix():sha(lock)}
    months=PLAN["warm"]+PLAN["months"]
    with threadpool_limits(limits=1,user_api="blas"):
        for i,fold in enumerate(months):
            warm=fold in PLAN["warm"]
            windows=t.windows(fold)
            for seed in PLAN["seeds"]:
                folder=ROOT/fold/str(seed)
                folder.mkdir(parents=True,exist_ok=True)
                weights=(OLD if warm else ROOT)/fold/str(seed)
                receipt=read(weights/"fit.json")
                matrix=folder/"calibration.npz"
                path=folder/"plans.json.gz"
                stats=folder/"selection.json"
                previous=[] if warm else [ROOT/f/str(seed)/"calibration.npz" for f in reversed(months[i-3:i])]
                ident=dict(training=sha(lock),code=code,prior={p.as_posix():sha(p) for p in previous})
                if stats.exists():
                    r=read(stats)
                    assert r["inputs"]==ident and r["matrix"]==sha(matrix)
                    if not warm:
                        assert r["plans"]==sha(path)
                else:
                    start=time.perf_counter()
                    current=evidence(t,windows,gain_heads.load(bundle_from(weights,receipt),DEVICE))
                    np.savez_compressed(matrix,**current)
                    past=[]
                    for p in previous:
                        with np.load(p) as data:
                            past.append(dict(data))
                    if not warm:
                        assert len(past)==3
                        m=dict(version=VERSION,fold=fold,seed=seed,channels=t.channels,actions=list(gain_heads.NAMES),
                               scale="Weather DLinear train-standardized",base=t.identity["base_checkpoint"],
                               heads_sha=receipt["heads_sha"],ridge_sha=receipt["ridge_sha"],plans=plans(current,past))
                        path.write_bytes(gzip.compress(json.dumps(m,allow_nan=False,separators=(",",":")).encode(),mtime=0))
                        Maps(read_plans(folder)["plans"],"cpu")
                    write(stats,dict(inputs=ident,matrix=sha(matrix),plans=None if warm else sha(path),
                         support=current["support"].tolist(),prior_weight=history(past)[1],
                         windows={k:len(v) for k,v in windows.items()},seconds=time.perf_counter()-start))
                for p in ([matrix,stats] if warm else [matrix,stats,path]):
                    files[p.as_posix()]=sha(p)
            print(fold,"historical evidence" if warm else "locked",flush=True)
    locked(ROOT/"policy_lock.json",dict(files=files))


if __name__=="__main__":
    main()
