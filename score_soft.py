"""Score the whole locked panel once. Save sufficient statistics for hindsight only."""
import numpy as np
import pandas as pd
import torch

import gain_heads
from gain_runtime import bundle_from,read_plans
from native import sha,write
from oci_study import DEVICE
from soft_data import ROOT,PLAN,Timeline
from soft_policy import FIELDS,statistics,diagonal,optimum
from soft_runtime import Maps,load_predictor
from train_gain import verify


def breakdown(fold,seed,manifest,stats,n):
    rows=[]
    for arm,targets in manifest["plans"].items():
        for c,t in enumerate(targets):
            q=np.asarray(t["q"])
            v=diagonal(q,{k:stats[k][c] for k in FIELDS})
            for k,g in enumerate(t["groups"]):
                j=g["action"]
                d,p=v[:,:,g["cols"]].sum(-1)
                a=g["alpha"]
                best,score=optimum(d,p)
                executed=a*(d[j]+(1-a)*p[j])
                rows.append(dict(fold=fold,seed=seed,arm=arm,channel=manifest["channels"][c],n=n,
                    slot=k,rank=len(g["cols"]),band=g["band"],expert=gain_heads.NAMES[j],
                    original=gain_heads.NAMES[g.get("original_action",j)],alpha=a,full_gain=d[j],
                    executed_gain=executed,oracle_scale=best[j],scale_gain=score[j],match_gain=score.max(),
                    prediction_energy=a*a*p[j]))
    return pd.DataFrame(rows)


@torch.inference_mode()
def score(t,fold,seed,ids):
    folder=ROOT/fold/str(seed)
    manifest=read_plans(folder)
    if (manifest["fold"],manifest["seed"],manifest["channels"],manifest["base"])!=(fold,seed,t.channels,t.identity["base_checkpoint"]):
        raise ValueError("Incorrect model binding")
    experts=gain_heads.load(bundle_from(folder,manifest),DEVICE)
    maps=Maps(manifest["plans"],DEVICE)
    names=["base"]+maps.names
    stats={k:0. for k in FIELDS}
    base=np.zeros(21)
    keep=[i for i,c in enumerate(t.channels) if c!="rain (mm)"]
    frames=[]
    error_max=0.
    for start in range(0,len(ids),48):
        ix=ids[start:start+48]
        x,b,y=t.batch(ix)
        residual=(y.double()-b).mT
        target=residual@maps.dct
        p=experts(x,b)
        for k,v in zip(FIELDS,statistics(target,p)):
            stats[k]=stats[k]+v.cpu().numpy()*len(ix)/len(ids)
        base+=residual.square().mean(2).sum(0).cpu().numpy()/len(ids)
        a=maps.coefficients(p)
        delta=maps.synthesize(a)
        if start==0:
            deploy=load_predictor(folder,device=DEVICE)
            out=deploy.predict(x,b,t.channels,t.channels,True)
            torch.testing.assert_close(out["prediction"],b+delta[:,maps.names.index("soft")].mT,atol=2e-6,rtol=2e-6)
            torch.testing.assert_close(out["prediction"],b+out["component_predictions"].sum(1),atol=1e-9,rtol=1e-9)
        e=torch.cat([residual[:,None],residual[:,None]-delta],1)
        mse=e.square().mean((2,3))
        mae=e.abs().mean((2,3))
        gains=((2*maps.rotate_target(target)-a)*a).mean((2,3))
        err=float((mse[:,:1]-mse[:,1:]-gains).abs().max())
        if not torch.isfinite(mse).all() or err>1e-8:
            raise ArithmeticError("Invalid orthogonal risk decomposition")
        error_max=max(error_max,err)
        trimmed=e[:,:,keep]
        data=torch.stack((mse,mae,trimmed.square().mean((2,3)),trimmed.abs().mean((2,3))),-1)
        frame=pd.DataFrame(data.cpu().numpy().reshape(-1,4),columns=["mse","mae","no_rain_mse","no_rain_mae"])
        frame["fold"],frame["seed"]=fold,seed
        frame["origin"]=np.repeat(t.ticks[ix],len(names))
        frame["arm"]=np.tile(names,len(ix))
        frames.append(frame)
    path=ROOT/fold/f"evaluation_{seed}.npz"
    np.savez_compressed(path,**stats,base=base,channels=np.asarray(t.channels),n=len(ids))
    rows=pd.concat(frames,ignore_index=True)
    groups=breakdown(fold,seed,manifest,stats,len(ids))
    totals=groups.groupby("arm").executed_gain.sum()/len(t.channels)
    scores=rows.groupby("arm").mse.mean()
    np.testing.assert_allclose(totals,scores.base-scores.loc[totals.index],atol=1e-9,rtol=0)
    return rows,groups,error_max,path


def main():
    verify(ROOT/"training_lock.json")
    verify(ROOT/"policy_lock.json")
    t=Timeline()
    errors,files=[],{}
    for fold in PLAN["months"]:
        ids=t.windows(fold)["evaluation"]
        panels,parts=[],[]
        if not len(ids):
            continue
        for seed in PLAN["seeds"]:
            panel,groups,err,path=score(t,fold,seed,ids)
            panels.append(panel)
            parts.append(groups)
            errors.append(err)
            files[path.as_posix()]=sha(path)
        for name,frames in [("origins",panels),("groups",parts)]:
            path=ROOT/fold/(name+".csv.gz")
            pd.concat(frames,ignore_index=True).to_csv(path,index=False,compression=dict(method="gzip",mtime=0,compresslevel=3))
            files[path.as_posix()]=sha(path)
        print(fold,"scored",flush=True)
    write(ROOT/"evaluation.json",dict(policy_lock=sha(ROOT/"policy_lock.json"),source=sha(__file__),
                                    max_gain_identity_error=max(errors),files=files))


if __name__=="__main__":
    main()
