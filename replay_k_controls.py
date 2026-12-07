"""Rebuild the previous seven controls on the exact new task/fold/seed experts.

The archived losses enter only the final numerical replay audit. All control
plans are locked before scoring any evaluation origins within a task.
"""
import argparse
import gzip
import json

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

import cross_heads
from cal_policy import apply,describe
from cross_cuts import partition
from cross_geometry import directory
from cross_study import ROOT as PREVIOUS
from fit_calibration import matrix
from gain_runtime import Maps,bundle_from
from k_data import ROOT,TASKS,SEEDS,DEVICE,Data
from native import sha,write
from oci_study import read
from online_policy import settled,strengths
from soft_policy import history,pool,refine,diagonal,plans
from train_gain import verify
from weather_roll_data import locked

PRIMARY=["online","online_ridge","cal_ridge","ridge_constant"]
FIXED=["online_fixed_matched","online_fixed_ridge"]
ARMS=[*PRIMARY,*FIXED,"free"]
CODE=["replay_k_controls.py","soft_policy.py","gain_policy.py","audit_rotation_bound.py",
      "cal_policy.py","online_policy.py","gain_runtime.py","cross_cuts.py","reports_cal/attenuation.json"]


def choose(current,prev,models):
    source=plans(current,prev,stress=False)
    pooled,mass=history(prev)
    result={k:[] for k in ARMS}
    for c,template in enumerate(source["fixed"]):
        match,scale=[pool(current,c,n,pooled,mass) for n in (3,4)]
        def shrink(plan,kind,recipe="cal"):
            return apply(plan,describe(plan,c,current,prev),models[kind][recipe])
        result["online"].append(shrink(source["soft"][c],"soft"))
        ridge=shrink(source["soft_ridge"][c],"soft_ridge")
        result["online_ridge"].append(ridge)
        result["cal_ridge"].append(ridge)
        result["ridge_constant"].append(shrink(source["soft_ridge"][c],"soft_ridge","constant"))
        for name,kind,limit in zip(FIXED,("soft","soft_ridge"),(7,5)):
            result[name].append(shrink(refine(template,match,scale,limit=limit),kind))
        d,v=diagonal(np.eye(8),match)[:,:5]
        edges,_=partition(d,v,7)
        groups=[dict(cols=list(range(a,b)),action=0,band="low" if j<4 else "high")
                for j,(a,b) in enumerate(zip(edges,edges[1:]))]
        free=refine(dict(q=np.eye(8).tolist(),groups=groups),match,scale,limit=5)
        result["free"].append(shrink(free,"soft_ridge"))
    return result


def lock_plans(data):
    root=data.root
    lock=root/"training_lock.json"
    verify(lock)
    files={p:sha(p) for p in CODE}
    files[lock.as_posix()]=sha(lock)
    models=read("reports_cal/attenuation.json")["models"]
    blocks=list(data.blocks)
    for f in data.folds:
        i=blocks.index(f)
        for seed in SEEDS:
            folder=root/f/str(seed)
            path=folder/"controls.json.gz"
            recent=[root/b/str(seed)/"calibration.npz" for b in reversed(blocks[max(0,i-3):i])]
            plans=choose(matrix(folder/"calibration.npz"),[matrix(p) for p in recent],models)
            payload=dict(task=data.task,fold=f,seed=seed,channels=data.channels,base=data.binding,
                         prior={p.as_posix():sha(p) for p in recent},plans=plans)
            blob=gzip.compress(json.dumps(payload,allow_nan=False).encode(),mtime=0)
            if path.exists():
                if gzip.decompress(path.read_bytes())!=gzip.decompress(blob):
                    raise ValueError("Changed control plan")
            else:
                path.write_bytes(blob)
            files[path.as_posix()]=sha(path)
    locked(root/"control_selection.json",dict(files=files))


@torch.inference_mode()
def score(data,fold,seed):
    folder=data.root/fold/str(seed)
    choices=json.loads(gzip.decompress((folder/"controls.json.gz").read_bytes()))["plans"]
    maps=Maps(choices,DEVICE)
    net=cross_heads.load(bundle_from(folder,read(folder/"fit.json")),DEVICE)
    n_groups=int(maps.owner.max())+1
    shape=(len(ARMS),data.c,n_groups)
    prior=np.zeros(shape)
    action=np.zeros(shape,dtype=np.int64)
    online=np.zeros(shape,dtype=bool)
    for i,arm in enumerate(ARMS):
        for c,t in enumerate(choices[arm]):
            for k,g in enumerate(t["groups"]):
                action[i,c,k]=g["action"]
                prior[i,c,k]=g["alpha"]
                online[i,c,k]=arm not in ("cal_ridge","ridge_constant") and g["band"]=="low"
    # Keep selected raw actions even at initial zero strength, as in the online runtime.
    maps.action=torch.as_tensor(action,device=DEVICE).gather(2,maps.owner)
    ticks=np.asarray(data.blocks[fold]["evaluation"],dtype=np.int64)
    chunks=[slice(i,i+64) for i in range(0,len(ticks),64)]
    moments=[]
    for sl in chunks:
        x,b,y=data.batch(ticks[sl])
        raw=maps.coefficients(net(x,b))
        target=maps.rotate_target((y.double()-b).mT@maps.dct)
        v=torch.stack((raw*target,raw.square()),1)
        s=torch.zeros((*v.shape[:-1],n_groups),device=DEVICE,dtype=torch.double)
        s.scatter_add_(-1,maps.owner[None,None].expand_as(v),v)
        moments.append(s.cpu().numpy())
    moments=np.concatenate(moments)
    alpha=np.broadcast_to(prior,(len(ticks),*shape)).copy()
    # Prefix sums stop at the latest fully settled origin, s + 96 <= t.
    mass=settled(ticks,np.ones(len(ticks)))[:,None]
    alpha[:,online]=strengths(prior[online],action[online],settled(ticks,moments[:,0][:,online]),
                              settled(ticks,moments[:,1][:,online]),mass,"family")
    del moments
    frames=[]
    for sl in chunks:
        x,b,y=data.batch(ticks[sl])
        raw=maps.coefficients(net(x,b))
        w=torch.as_tensor(alpha[sl],device=DEVICE).gather(-1,maps.owner[None].expand_as(raw))
        e=(y.double()-b).mT
        err=torch.cat((e[:,None],e[:,None]-maps.synthesize(w*raw)),1)
        losses=torch.stack((err.square().mean((2,3)),err.abs().mean((2,3))),dim=-1)
        if not torch.isfinite(losses).all():
            raise ArithmeticError("Nonfinite losses")
        frames.append(pd.DataFrame(losses.cpu().numpy().reshape(-1,2),columns=["mse","mae"])
                      .assign(fold=fold,seed=seed,origin=np.repeat(ticks[sl],len(ARMS)+1),
                              arm=np.tile(["base",*ARMS],len(x))))
    return pd.concat(frames,ignore_index=True)


def compare(task,frame):
    old=[]
    files={}
    def load(path,names):
        files[path.as_posix()]=sha(path)
        df=pd.read_csv(path)
        old.append(df[df.arm.isin(names)])
    for f in frame.fold.unique():
        load(directory(task)/f/"origins.csv.gz",["base",*PRIMARY])
        load(PREVIOUS/"fixed"/task/f/"origins.csv.gz",FIXED)
    load(PREVIOUS/"free"/task/"origins.csv.gz",["free"])
    keys=["fold","seed","origin","arm"]
    pair=frame.merge(pd.concat(old,ignore_index=True)[keys+["mse","mae"]],on=keys,validate="one_to_one",
                     suffixes=("","_old"),how="outer",indicator=True)
    if not (pair._merge=="both").all():
        raise ValueError("Archive origin set mismatch")
    for loss in ("mse","mae"):
        pair[loss+"_abs"]=(pair[loss]-pair[loss+"_old"]).abs()
    check=pair[pair.arm.isin(["base","online_fixed_ridge","free"])]
    np.testing.assert_allclose(check[["mse","mae"]],check[["mse_old","mae_old"]],atol=1e-9,rtol=1e-9)
    return pair.groupby("arm",as_index=False).agg(
        mse=("mse","mean"),mse_old=("mse_old","mean"),max_abs_mse=("mse_abs","max"),
        mae=("mae","mean"),mae_old=("mae_old","mean"),max_abs_mae=("mae_abs","max")),files


def run(task):
    data=Data(task)
    root=data.root
    if (root/"controls.json").exists():
        verify(root/"controls.json")
        print(task,"verified existing controls",flush=True)
        return
    lock_plans(data)
    selection=root/"control_selection.json"
    verify(selection)
    files={selection.as_posix():sha(selection)}
    frames=[]
    for f in data.folds:
        path=root/f/"controls.csv.gz"
        panel=pd.concat([score(data,f,s) for s in SEEDS],ignore_index=True)
        panel.to_csv(path,index=False,compression=dict(method="gzip",mtime=0,compresslevel=3))
        files[path.as_posix()]=sha(path)
        frames.append(panel)
        print(task,f,"matched controls",flush=True)
    audit,reference=compare(task,pd.concat(frames,ignore_index=True))
    path=root/"control_replay.csv"
    audit.to_csv(path,index=False)
    files[path.as_posix()]=sha(path)
    write(root/"controls.json",dict(files={**files,**reference},arms=["base",*ARMS],folds=data.folds))
    verify(root/"controls.json")
    print(audit.to_string(index=False),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tasks",nargs="+",choices=TASKS)
    torch.set_num_threads(1)
    with threadpool_limits(limits=1,user_api="blas"):
        for task in parser.parse_args().tasks:
            run(task)
