"""Score the locked raw predictors and preselected gates only on the chronological suffix."""
import math
import numpy as np
import pandas as pd
import torch

from train_weather_stability import (PLAN,ROOT,CASE,H,calendar,check_training,load_arm,output,
                                      period_data,base_risks)
from native_oci_v2 import export_bank,model_path
from oci_runtime import Model
from oci_study import read,sync
from study_oci_v2 import DEVICE,select_rows
from native import sha,write


@torch.inference_mode()
def measure(model,data):
    rows=[]
    for ix in torch.arange(len(data[0]),device=DEVICE).split(16):
        x,b,y,g=select_rows(data,ix)
        p=model(x,b,g,"aux")
        err=p["prediction"].double()-y
        delta=p["prediction"].double()-b
        cols=torch.stack((err.square().mean((1,2)),err.abs().mean((1,2)),delta.square().mean((1,2)),
                          (delta*(y.double()-b)).mean((1,2)),p["raw_final_coefficients"].abs().amax((1,2)).double()),1)
        if not torch.isfinite(cols).all():
            raise FloatingPointError("nonfinite suffix output")
        rows.append(cols.cpu().numpy())
    arr=np.concatenate(rows)
    return arr


def individual(frame):
    groups=[]
    for (seed,arm),f in frame.groupby(["seed","arm"]):
        for policy in ("always_on","mean_gate","four_period_gate"):
            on=True if policy=="always_on" else bool(f[policy].iloc[0])
            mse=f.raw_mse if on else f.base_mse
            mae=f.raw_mae if on else f.base_mae
            groups.append(dict(seed=seed,arm=arm,policy=policy,enabled=on,mse=mse.mean(),mae=mae.mean(),
                               gain=(f.base_mse-mse).mean(),base_mse=f.base_mse.mean(),base_mae=f.base_mae.mean(),
                               negative_origin_fraction=(mse>f.base_mse).mean(),max_abs_raw_coef=f.abs_coef.max()))
    return pd.DataFrame(groups)


def intervals(frame):
    d=frame[frame.arm.isin(PLAN["arms"])].copy()
    pairs=[]
    for gate in ("always_on","four_period_gate"):
        d["loss"]=d.raw_mse if gate=="always_on" else np.where(d[gate],d.raw_mse,d.base_mse)
        wide=d.pivot(index=["origin","seed"],columns="arm",values="loss")
        wide["base"]=d.groupby(["origin","seed"]).base_mse.first()
        for comparator in ("base","unstable_full","mlp_matched","role_frozen_mlp"):
            effect=(wide[comparator]-wide.stable_full).groupby("origin").mean().to_numpy()
            n=len(effect)
            blocks=np.lib.stride_tricks.sliding_window_view(effect,H)
            rng=np.random.default_rng(18267)
            means=[blocks[rng.integers(0,len(blocks),math.ceil(n/H))].ravel()[:n].mean() for _ in range(2000)]
            l,u=np.quantile(means,[.025,.975])
            pairs.append(dict(policy=gate,reference=comparator,reference_minus_stable=effect.mean(),lower=l,upper=u,n=n))
    return pd.DataFrame(pairs)


def main():
    cache,meta,_,bp,bank=export_bank(CASE)
    check_training(bp)
    frozen=read(ROOT/"deployment_lock.json")
    assert frozen["training_lock"]==sha(ROOT/"training_lock.json") and frozen["gate_code"]==sha("weather_gate.py")
    edges,stop=calendar(meta)
    assert frozen["calibration_edges"]==edges.tolist() and frozen["suffix_stop"]==stop
    data,origins=period_data(cache,meta,bank,edges[-1],stop)
    base=base_risks(data)
    frames=[]
    for seed in PLAN["seeds"]:
        for arm in PLAN["arms"]:
            entry=frozen["decisions"][f"{seed}/{arm}"]
            path=output(seed)/(arm+".pt")
            dest=output(seed)/(arm+"_deploy.pt")
            assert sha(path)==entry["raw"] and sha(dest)==entry["deploy"]
            model=load_arm(path,arm)
            raw=measure(model,data)
            decision=entry["policy"]
            deployed=load_arm(dest,arm)
            assert bool(deployed.enabled)==decision["enabled"]
            # End-to-end parity against serialized decision for distinct beginning/end windows.
            for section in (np.arange(16),np.arange(len(origins)-16,len(origins))):
                subset=select_rows(data,torch.tensor(section,device=DEVICE))
                actual=measure(deployed,subset)[:,0]
                np.testing.assert_allclose(actual,(raw[:,0] if decision["enabled"] else base[:,0])[section],atol=2e-6,rtol=1e-5)
            frames.append(pd.DataFrame(dict(seed=seed,arm=arm,origin=origins,base_mse=base[:,0],base_mae=base[:,1],
                raw_mse=raw[:,0],raw_mae=raw[:,1],energy=raw[:,2],inner=raw[:,3],abs_coef=raw[:,4],
                mean_gate=decision["mean_gate_enabled"],four_period_gate=decision["enabled"])))
            print(seed,arm,round(raw[:,0].mean(),7),decision["enabled"],flush=True)
    df=pd.concat(frames,ignore_index=True)
    df.to_csv(ROOT/"suffix_origins.csv.gz",index=False)
    per=individual(df)
    per.to_csv(ROOT/"suffix_by_seed.csv",index=False)
    per.groupby(["arm","policy"])[["mse","mae","gain","base_mse","base_mae","negative_origin_fraction"]].mean().to_csv(ROOT/"suffix_summary.csv")
    intervals(df).to_csv(ROOT/"paired.csv",index=False)
    # Previously archived recovery is descriptive. It saw neither the new gate nor the new fit.
    old=model_path(CASE,2027,"role_full")
    previous=measure(Model.load(old).to(DEVICE),data)
    write(ROOT/"score_receipt.json",dict(deployment_lock=sha(ROOT/"deployment_lock.json"),score_code=sha(__file__),
         n=len(origins),start=int(origins[0]),last_origin=int(origins[-1]),stop=stop,origins_sha=sha(ROOT/"suffix_origins.csv.gz"),
         base_mse=base[:,0].mean(),base_mae=base[:,1].mean(),previous_recovery_sha=sha(old),
         previous_recovery_raw_mse=previous[:,0].mean(),previous_recovery_raw_mae=previous[:,1].mean()))


if __name__=="__main__":
    main()
