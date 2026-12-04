"""Fit attenuation only on archived 2023 out-of-fit decisions and their later realized risks."""
import numpy as np
import pandas as pd

from cal_data import ROOT,DEV
from cal_policy import VARIANTS,FEATURES,describe,fit_model
from gain_runtime import read_plans
from native import sha,write
from oci_study import read
from soft_policy import diagonal
from train_gain import verify
from weather_roll_data import locked

SOURCES={"soft":"cal","soft_fixed":"cal_fixed","soft_ridge":"cal_ridge"}


def matrix(path):
    with np.load(path) as data:
        return dict(data)


def development():
    protocol=read(DEV/"protocol.json")
    months=protocol["warm"]+protocol["months"]
    if any(f>="2024-01" for f in months):
        raise ValueError("Development data crosses the new year")
    for name in ("policy_lock","evaluation"):
        verify(DEV/(name+".json"))
    if read(DEV/"evaluation.json")["policy_lock"]!=sha(DEV/"policy_lock.json"):
        raise ValueError("Development choices differ from the evaluated ones")
    rows=[]
    for i in range(3,len(months)):
        fold=months[i]
        for seed in protocol["seeds"]:
            def original(j):
                return matrix(DEV/months[j]/str(seed)/"calibration.npz")
            current=original(i)
            past=[original(i-j) for j in (1,2,3)]
            original_plans=read_plans(DEV/fold/str(seed))
            observed=matrix(DEV/fold/f"evaluation_{seed}.npz")
            assert list(observed["channels"])==original_plans["channels"]
            n=int(observed["n"])
            for arm in SOURCES:
                for c,t in enumerate(original_plans["plans"][arm]):
                    features=describe(t,c,current,past)
                    moments=diagonal(np.asarray(t["q"]),{k:observed[k][c] for k in ("low","high","power_low","power_high")})
                    for slot,(g,row) in enumerate(zip(t["groups"],features)):
                        d,v=moments[:,g["action"],:][:,g["cols"]].sum(1)
                        a=g["alpha"]
                        rows.append(dict(fold=fold,seed=seed,channel=original_plans["channels"][c],slot=slot,
                            arm=arm,n=n,weighted_energy=n*a*a*max(0.,v),weighted_cross=n*a*(d+v)/2,**row))
    return pd.DataFrame(rows)


def main():
    rows=development()
    path=ROOT/"development.csv.gz"
    rows.to_csv(path,index=False,compression=dict(method="gzip",mtime=0))
    models={}
    for arm in SOURCES:
        subset=rows[rows.arm==arm]
        models[arm]={k:fit_model(subset,k) for k in VARIANTS}
    p=ROOT/"attenuation.json"
    locked(p,dict(development_year=2023,features=list(FEATURES),models=models))
    paths=[path,p,ROOT/"protocol.json",DEV/"protocol.json",DEV/"policy_lock.json",DEV/"evaluation.json"]
    files={v.as_posix():sha(v) for v in paths}
    for src in ("fit_calibration.py","cal_policy.py","soft_policy.py"):
        files[src]=sha(src)
    locked(ROOT/"calibrator_lock.json",dict(files=files))
    print(len(rows),"historical decisions fitted",models["soft"]["cal"])


if __name__=="__main__":
    main()
