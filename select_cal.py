"""Construct pre-month policies with frozen development coefficients. No evaluation labels."""
import gzip
import json
import time

import numpy as np
import torch
from threadpoolctl import threadpool_limits

import gain_heads
from cal_data import ROOT,DEV,PLAN,Timeline
from cal_policy import apply,describe
from cal_runtime import Maps,VERSION
from fit_calibration import matrix,SOURCES
from gain_runtime import bundle_from,read_plans
from native import sha,write
from oci_study import DEVICE,read
from select_soft import evidence
from soft_policy import plans
from train_gain import verify
from weather_roll_data import locked


def calibrate(current,previous,models):
    original=plans(current,previous,stress=False)
    output={k:original[k] for k in (*SOURCES,"soft_local","dynamic","fixed","fixed_no_gate","no_gate","legacy_fixed4")}
    for source,name in SOURCES.items():
        recipes={name:(models[source]["cal"],None)}
        if source=="soft":
            recipes.update({k:(v,None) for k,v in models[source].items() if k!="cal"})
            recipes["low_adjust"]=(models[source]["cal"],"low")
            recipes["high_adjust"]=(models[source]["cal"],"high")
        for c,t in enumerate(original[source]):
            features=describe(t,c,current,previous)
            for key,(recipe,only) in recipes.items():
                output.setdefault(key,[]).append(apply(t,features,recipe,only))
    return output


def main():
    torch.set_num_threads(1)
    t=Timeline()
    files={}
    for name in ("training_lock","calibrator_lock"):
        p=ROOT/(name+".json")
        verify(p)
        files[p.as_posix()]=sha(p)
    code={s:sha(s) for s in ("select_cal.py","select_soft.py","cal_runtime.py","soft_runtime.py",
                             "gain_runtime.py","gain_policy.py","audit_rotation_bound.py")}
    files.update(code)
    models=read(ROOT/"attenuation.json")["models"]
    months=PLAN["warm"]+PLAN["months"]
    def archive(f):
        return DEV if f in PLAN["warm"] else ROOT
    with threadpool_limits(limits=1,user_api="blas"):
        for i in range(3,len(months)):
            f=months[i]
            windows=t.windows(f)
            for seed in PLAN["seeds"]:
                folder=ROOT/f/str(seed)
                prior=[archive(m)/m/str(seed)/"calibration.npz" for m in reversed(months[i-3:i])]
                path,stats,record=[folder/name for name in ("plans.json.gz","selection.json","calibration.npz")]
                ident=dict(code=code,training=sha(ROOT/"training_lock.json"),calibrator=sha(ROOT/"calibrator_lock.json"),
                           prior={p.as_posix():sha(p) for p in prior})
                if stats.exists():
                    r=read(stats)
                    assert r["inputs"]==ident and r["plans"]==sha(path) and r["matrix"]==sha(record)
                else:
                    start=time.perf_counter()
                    receipt=read(folder/"fit.json")
                    expert=gain_heads.load(bundle_from(folder,receipt),DEVICE)
                    current=evidence(t,windows,expert)
                    np.savez_compressed(record,**current)
                    policy=calibrate(current,[matrix(p) for p in prior],models)
                    m=dict(version=VERSION,fold=f,seed=seed,channels=t.channels,actions=list(gain_heads.NAMES),
                           scale="Weather DLinear train-standardized",base=t.identity["base_checkpoint"],
                           heads_sha=receipt["heads_sha"],ridge_sha=receipt["ridge_sha"],plans=policy)
                    path.write_bytes(gzip.compress(json.dumps(m,allow_nan=False,separators=(",",":")).encode(),mtime=0))
                    Maps(read_plans(folder)["plans"],"cpu")
                    write(stats,dict(inputs=ident,matrix=sha(record),plans=sha(path),
                        support=current["support"].tolist(),windows={k:len(v) for k,v in windows.items()},
                        seconds=time.perf_counter()-start))
                for p in [*prior,path,stats,record]:
                    files[p.as_posix()]=sha(p)
            print(f,"locked",flush=True)
    locked(ROOT/"policy_lock.json",dict(files=files))


if __name__=="__main__":
    main()
