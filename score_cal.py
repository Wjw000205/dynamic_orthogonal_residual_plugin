"""Score locked 2024 policies on identical origins, retaining moments for verification."""
import numpy as np
import pandas as pd
import torch

import gain_heads
from cal_data import ROOT,PLAN,Timeline
from cal_runtime import Maps,load_predictor
from gain_runtime import bundle_from,read_plans
from native import sha,write
from oci_study import DEVICE
from score_soft import breakdown
from soft_policy import FIELDS,statistics
from train_gain import verify


@torch.inference_mode()
def score(t,fold,seed,ids):
    folder=ROOT/fold/str(seed)
    m=read_plans(folder)
    if (m["fold"],m["seed"],m["channels"],m["base"])!=(fold,seed,t.channels,t.identity["base_checkpoint"]):
        raise ValueError("Changed model binding")
    experts=gain_heads.load(bundle_from(folder,m),DEVICE)
    maps=Maps(m["plans"],DEVICE)
    names=["base",*maps.names]
    keep=[i for i,s in enumerate(t.channels) if s!="rain (mm)"]
    stats={k:0. for k in FIELDS}
    base=np.zeros(21)
    frames=[]
    worst=0.
    for start in range(0,len(ids),48):
        ix=ids[start:start+48]
        x,b,y=t.batch(ix)
        e=(y.double()-b).mT
        a=e@maps.dct
        p=experts(x,b)
        for k,v in zip(FIELDS,statistics(a,p)):
            stats[k]+=v.cpu().numpy()*len(ix)/len(ids)
        base+=e.square().mean(2).sum(0).cpu().numpy()/len(ids)
        pred=maps.coefficients(p)
        delta=maps.synthesize(pred)
        if start==0:
            deploy=load_predictor(folder,device=DEVICE)
            out=deploy.predict(x,b,t.channels,t.channels,True)
            torch.testing.assert_close(out["prediction"],b+delta[:,maps.names.index("cal")].mT,atol=2e-6,rtol=2e-6)
            torch.testing.assert_close(out["prediction"],b+out["component_predictions"].sum(1),atol=1e-9,rtol=1e-9)
        err=torch.cat((e[:,None],e[:,None]-delta),dim=1)
        mse=err.square().mean((2,3))
        gain=((2*maps.rotate_target(a)-pred)*pred).mean((2,3))
        discrepancy=float((mse[:,:1]-mse[:,1:]-gain).abs().max())
        if not torch.isfinite(mse).all() or discrepancy>1e-8:
            raise ArithmeticError("Invalid forecast or risk identity")
        worst=max(worst,discrepancy)
        trimmed=err[:,:,keep]
        data=torch.stack((mse,err.abs().mean((2,3)),trimmed.square().mean((2,3)),trimmed.abs().mean((2,3))),-1)
        frame=pd.DataFrame(data.cpu().numpy().reshape(-1,4),columns=["mse","mae","no_rain_mse","no_rain_mae"])
        frame["fold"],frame["seed"]=fold,seed
        frame["origin"]=np.repeat(t.ticks[ix],len(names))
        frame["arm"]=np.tile(names,len(ix))
        frames.append(frame)
    path=ROOT/fold/f"evaluation_{seed}.npz"
    np.savez_compressed(path,**stats,base=base,channels=np.asarray(t.channels),n=len(ids))
    panel=pd.concat(frames,ignore_index=True)
    groups=breakdown(fold,seed,m,stats,len(ids))
    # Same traversal as score_soft.breakdown. Validate alignment explicitly.
    raw=[g for arm in m["plans"].values() for target in arm for g in target["groups"]]
    np.testing.assert_array_equal(groups.alpha,[g["alpha"] for g in raw])
    for k in ("alpha_before","uncertainty","instability","reversal","attenuation"):
        groups[k]=[g.get(k,np.nan) for g in raw]
    totals=groups.groupby("arm").executed_gain.sum()/len(t.channels)
    scores=panel.groupby("arm").mse.mean()
    np.testing.assert_allclose(totals,scores.base-scores.loc[totals.index],atol=1e-9,rtol=0)
    return panel,groups,worst,path


def main():
    for lock in ("training_lock","calibrator_lock","policy_lock"):
        verify(ROOT/(lock+".json"))
    t=Timeline()
    files={}
    worst=0.
    for fold in PLAN["months"]:
        ids=t.windows(fold)["evaluation"]
        if not len(ids):
            continue
        panels,groups=[],[]
        for seed in PLAN["seeds"]:
            frame,parts,err,path=score(t,fold,seed,ids)
            panels.append(frame)
            groups.append(parts)
            worst=max(worst,err)
            files[path.as_posix()]=sha(path)
        for name,frames in [("origins",panels),("groups",groups)]:
            path=ROOT/fold/(name+".csv.gz")
            pd.concat(frames,ignore_index=True).to_csv(path,index=False,compression=dict(method="gzip",mtime=0,compresslevel=3))
            files[path.as_posix()]=sha(path)
        print(fold,"scored",flush=True)
    write(ROOT/"evaluation.json",dict(policy_lock=sha(ROOT/"policy_lock.json"),source=sha(__file__),
                                    breakdown=sha("score_soft.py"),max_gain_identity_error=worst,files=files))


if __name__=="__main__":
    main()
