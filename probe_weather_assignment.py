"""Retrospective selector on frozen rolling predictions. Fit assignment on select only."""
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from native import sha,write
from weather_roll_data import Timeline,ROOT,PLAN,DEVICE,H,read
from train_weather_split import anchor_path,folder
from weather_split_model import SplitModel
from oci_runtime import Model
from weather_split_stats import moving_block_sum

OUT=ROOT/"assignment_probe"
NAMES=["base","anchor",*PLAN["arms"]]
POLICIES=["union","owner","state_union","state_owner","state_column"]


def groups(policy,state,owner):
    col=np.broadcast_to(np.arange(owner.shape[1]),owner.shape)
    key=col if policy=="state_column" else owner if policy.endswith("owner") else np.zeros_like(owner)
    if policy.startswith("state_"):
        key=state[:,None]*16+key
    return np.where(owner>=0,key,-1)


@torch.inference_mode()
def losses(t,idx,anchor,nets):
    columns=[]
    for ix in np.array_split(idx,range(64,len(idx),64)):
        x,b,y,g=t.batch(ix)
        z=anchor.encoder(x,b)
        u=g.columns()
        a0=u.mT@anchor.initial(z).squeeze(-1)
        candidates=[torch.zeros_like(a0),a0]+[net.decode(z,b,g,"coefficients") for net in nets]
        error=y.double()-b
        target=u.double().mT@error
        outside=(error-u.double()@target).square().mean((1,2))
        loss=torch.stack([(a.double()-target).square().sum(-1)/(H*b.size(2)) for a in candidates],-1)
        columns.append((loss,outside,g.state,g.owner))
    return tuple(torch.cat(v).cpu().numpy() for v in zip(*columns))


def assign(policy,sel,test):
    loss,_,state,owner=sel
    keys=groups(policy,state,owner)
    future=groups(policy,test[2],test[3])
    selected=np.zeros_like(future)
    choices=[]
    for k in sorted(set(keys.ravel())|set(future.ravel())):
        if k<0:
            continue
        scores=loss[keys==k].sum(0)
        best=int(scores.argmin())  # no calibration support or exact tie -> first candidate
        selected[future==k]=best
        n=int((keys==k).any(1).sum())
        choices.append(dict(policy=policy,group=int(k),select_origins=n,eval_origins=int((future==k).any(1).sum()),
                            expert=NAMES[best],**{name:v/max(1,n) for name,v in zip(NAMES,scores)}))
    cost=np.take_along_axis(test[0],selected[...,None],axis=2).squeeze(2).sum(1)+test[1]
    return cost,choices


def main():
    t=Timeline()
    lock=read(ROOT/"training_lock.json")
    assert all(sha(f)==v for f,v in lock["files"].items())
    OUT.mkdir(exist_ok=True)
    results,choices,states=[],[],[]
    historical=pd.read_csv(ROOT/"selected/by_seed_fold.csv").set_index(["fold","seed","arm"])
    for fold,_,sel,idx in t.folds():
        for seed in (2027,2028,2029):
            anchor=Model.load(anchor_path(seed)).to(DEVICE)
            nets=[(Model if a=="mlp_matched" else SplitModel).load(folder(fold,seed,a)/"selected.pt").to(DEVICE)
                  for a in PLAN["arms"]]
            calibration=losses(t,sel,anchor,nets)
            test=losses(t,idx,anchor,nets)
            frame=pd.DataFrame(test[0].sum(1)+test[1][:,None],columns=NAMES)
            for arm in PLAN["arms"]:
                ref=historical.loc[(fold,seed,arm)]
                np.testing.assert_allclose([frame.base.mean(),frame.anchor.mean(),frame[arm].mean()],
                                           [ref.base_mse,ref.anchor_mse,ref.mse],atol=3e-6,rtol=1e-5)
            for policy in POLICIES:
                frame[policy],rows=assign(policy,calibration,test)
                choices.extend(dict(fold=fold,seed=seed,**r) for r in rows)
            if seed==2027:
                for s in np.unique(test[2]):
                    ids=test[3][test[2]==s][0]
                    states.append(dict(fold=fold,state=s,n=int((test[2]==s).sum()),K=len(set(ids[ids>=0])),R=int((ids>=0).sum())))
            results.append(frame.assign(fold=fold,seed=seed,origin=t.ticks[idx]))
            print(fold,seed,flush=True)
    df=pd.concat(results,ignore_index=True)
    df.to_csv(OUT/"origins.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    pd.DataFrame(choices).to_csv(OUT/"assignments.csv",index=False)
    pd.DataFrame(states).to_csv(OUT/"states.csv",index=False)
    metrics=NAMES+POLICIES
    df.groupby(["fold","seed"])[metrics].mean().to_csv(OUT/"by_fold_seed.csv")
    df.groupby("seed")[metrics].mean().to_csv(OUT/"by_seed.csv")
    df.groupby("fold")[metrics].mean().to_csv(OUT/"by_fold.csv")
    pairs=[("union","owner"),("state_union","state_owner"),("state_owner","state_column"),("base","owner"),("base","state_owner")]
    by_origin=df.groupby(["fold","origin"])[metrics].mean()
    motion=np.zeros((2000,len(pairs)))
    rng=np.random.default_rng(48217)
    for _,group in by_origin.groupby(level=0):
        ticks=group.index.get_level_values("origin").to_numpy()
        diffs=np.column_stack([group[a]-group[b] for a,b in pairs])
        for part in np.split(diffs,np.flatnonzero(np.diff(ticks)!=1)+1):
            assert len(part)>=2*H
            motion+=moving_block_sum(part,H,len(motion),rng)
    paired=[]
    for j,(a,b) in enumerate(pairs):
        mean=float((by_origin[a]-by_origin[b]).mean())
        lo,hi=mean+np.quantile(motion[:,j]/len(by_origin),[.025,.975])
        paired.append(dict(reference=a,model=b,improvement=mean,lower=lo,upper=hi))
    pd.DataFrame(paired).to_csv(OUT/"paired.csv",index=False)
    write(OUT/"receipt.json",dict(source=sha(__file__),lock=sha(ROOT/"training_lock.json"),n_origins=len(by_origin),
        scope="retrospective selection only; six fixed candidates, pooled across target channels, unsupported groups use base",
        mse=by_origin.mean().to_dict(),records_sha=sha(OUT/"origins.csv.gz")))


if __name__=="__main__":
    main()
