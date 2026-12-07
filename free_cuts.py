"""Remove every interior DCT boundary constraint. Compare on frozen out-of-fit predictions."""
import argparse
import gzip
import json
import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from cross_cuts import partition
from cross_geometry import ALL,REFERENCE,directory,folds
from cross_study import ROOT,Data,SEEDS,DEVICE
from cal_policy import describe,apply
from fit_calibration import matrix
from gain_runtime import read_plans,bundle_from
from native import sha,write
from oci_study import read
from online_data import Timeline
from online_policy import settled,strengths
from soft_policy import history,pool,diagonal,refine
from train_gain import verify
import cross_heads
import gain_heads

OUT=ROOT/"free"


def choose(folder,m,reference,recipe):
    rec=read(folder/("selection.json" if reference else "fit.json"))
    priors=rec["inputs" if reference else "identity"]["prior"]
    if any(sha(p)!=h for p,h in priors.items()):
        raise ValueError("Changed calibration input")
    previous=[matrix(p) for p in priors]
    cur=matrix(folder/"calibration.npz")
    prior,mass=history(previous)
    plans,rows=[],[]
    for c,label in enumerate(m["channels"]):
        match,scale=[pool(cur,c,n,prior,mass) for n in (3,4)]
        d,v=diagonal(np.eye(8),match)[:,:5]
        edges,value=partition(d,v,7)
        groups=[dict(cols=list(range(a,b)),action=0,band="low" if j<4 else "high")
                for j,(a,b) in enumerate(zip(edges,edges[1:]))]
        chosen=refine(dict(q=np.eye(8).tolist(),groups=groups),match,scale,limit=5)
        np.testing.assert_allclose(sum(g["selection_gain"] for g in chosen["groups"]),value,atol=1e-12)
        # describe projects moments using the identity low basis. band here labels the
        # calibration family, even for groups straddling the old column-8 transition.
        plans.append(apply(chosen,describe(chosen,c,cur,previous),recipe))
        rows.append(dict(channel=label,position=c,calibration_gain=value,**{f"cut{i}":edges[i] for i in range(1,7)}))
    return plans,rows


def compile_plan(plan):
    owner=np.empty((len(plan),96),dtype=np.int64)
    choice=np.empty((len(plan),7),dtype=np.int64)
    prior=np.empty_like(choice,dtype=float)
    for c,t in enumerate(plan):
        np.testing.assert_array_equal(t["q"],np.eye(8))
        if len(t["groups"])!=7 or sum([g["cols"] for g in t["groups"]],[])!=list(range(96)):
            raise ValueError("Expected seven ordered intervals covering the full horizon")
        for j,g in enumerate(t["groups"]):
            if (g["band"]=="low")!=(j<4) or g["action"]>4:
                raise ValueError("Unexpected family or expert")
            owner[c,g["cols"]]=j
            choice[c,j]=g["action"]
            prior[c,j]=g["alpha"]
    return owner,choice,prior


def update(ticks,prior,choice,cross,power):
    w=np.broadcast_to(prior,cross.shape).copy()
    mass=settled(ticks,np.ones(len(ticks)))[:,None,None]
    w[...,:4]=strengths(prior[:,:4],choice[:,:4],settled(ticks,cross[...,:4]),
                        settled(ticks,power[...,:4]),mass,"family")
    return w


@torch.inference_mode()
def score(data,ticks,folder,m,plans,reference):
    net=(gain_heads if reference else cross_heads).load(bundle_from(folder,m),DEVICE)
    from orthogonal_bands import cosine_basis
    u=cosine_basis(96,device=DEVICE)
    ids=np.searchsorted(data.ticks,ticks) if reference else ticks
    owner,choice,prior=map(np.stack,zip(*(compile_plan(plan) for plan in plans)))
    groups=torch.as_tensor(owner,device=DEVICE)
    actions=torch.as_tensor(np.take_along_axis(choice,owner,-1),device=DEVICE)
    trace=[]
    # Only the group dot products and energies need to be kept between passes.
    for i in range(0,len(ids),64):
        x,b,y=data.batch(ids[i:i+64])
        experts=net(x,b)
        a=(y.double()-b).mT@u
        pair=[]
        for g,j in zip(groups,actions):
            p=experts.gather(2,j[None,:,None,:].expand(len(x),-1,-1,-1)).squeeze(2)
            stats=torch.stack((p*a,p.square()),1)
            dots=torch.zeros((*stats.shape[:-1],7),dtype=torch.double,device=DEVICE)
            dots.scatter_add_(-1,g[None,None].expand_as(stats),stats)
            pair.append(dots.cpu().numpy())
        trace.append(np.stack(pair,1))
    moments=np.concatenate(trace)
    weights=np.stack([update(ticks,prior[j],choice[j],moments[:,j,0],moments[:,j,1]) for j in range(len(plans))],1)
    frames=[]
    for i in range(0,len(ids),64):
        sl=slice(i,i+64)
        x,b,y=data.batch(ids[sl])
        experts=net(x,b)
        e=(y.double()-b).mT
        target=e@u
        for k,(g,j) in enumerate(zip(groups,actions)):
            p=experts.gather(2,j[None,:,None,:].expand(len(x),-1,-1,-1)).squeeze(2)
            w=torch.as_tensor(weights[sl,k],device=DEVICE)
            p=p*w.gather(-1,g[None].expand(len(x),-1,-1))
            gain=(2*target-p)*p
            err=e-p@u.T
            vals=torch.stack((err.square().mean((1,2)),err.abs().mean((1,2)),
                              gain[...,:8].sum(-1).mean(1)/96,gain[...,8:].sum(-1).mean(1)/96),1)
            torch.testing.assert_close(vals[:,2:].sum(1),e.square().mean((1,2))-vals[:,0],rtol=0,atol=1e-10)
            frames.append(pd.DataFrame(vals.cpu().numpy(),columns=["mse","mae","low","high"])
                          .assign(arm=["free","cuts"][k],origin=ticks[sl]))
    return pd.concat(frames,ignore_index=True)


def run(task):
    root=directory(task)
    verify(root/"policy_lock.json")
    cuts=ROOT/"cuts"/task
    verify(cuts/"evaluation.json")
    reference=task==REFERENCE
    data=Timeline() if reference else Data(task)
    recipe=read("reports_cal/attenuation.json")["models"]["soft_ridge"]["cal"]
    dest=OUT/task
    dest.mkdir(exist_ok=True)
    files={p.as_posix():sha(p) for p in [OUT/"protocol.json",root/"policy_lock.json",cuts/"evaluation.json",
           ROOT.parent/"free_cuts.py",ROOT.parent/"cross_cuts.py",ROOT.parent/"reports_cal/attenuation.json"]}
    jobs,rows=[],[]
    for f in folds(task):
        ticks=np.asarray(read(root/f/"windows.json")["evaluation"],dtype=np.int64)
        for seed in SEEDS:
            folder=root/f/str(seed)
            m=read_plans(folder)
            plan,details=choose(folder,m,reference,recipe)
            rows.extend(dict(**r,fold=f,seed=seed) for r in details)
            path=dest/f"{f}_{seed}.json.gz"
            path.write_bytes(gzip.compress(json.dumps(plan,allow_nan=False).encode(),mtime=0))
            files[path.as_posix()]=sha(path)
            old=json.loads(gzip.decompress((cuts/path.name).read_bytes()))
            jobs.append((f,seed,folder,ticks,m,[plan,old]))
    edges=pd.DataFrame(rows)
    key=["fold","seed","channel"]
    old=pd.read_csv(cuts/"boundaries.csv").groupby(key).calibration_gain.sum()
    diff=edges.set_index(key).calibration_gain-old
    if diff.isna().any() or diff.min() < -1e-10:
        raise ArithmeticError("Unconstrained calibration optimum below anchored optimum")
    edges["extra_calibration_gain"]=diff.reindex(edges.set_index(key).index).to_numpy()
    path=dest/"boundaries.csv"
    edges.to_csv(path,index=False)
    files[path.as_posix()]=sha(path)
    write(dest/"selection.json",dict(files=files.copy()))
    frames=[]
    for f,seed,folder,ticks,m,plans in jobs:
        frames.append(score(data,ticks,folder,m,plans,reference).assign(fold=f,seed=seed))
    frame=pd.concat(frames,ignore_index=True)
    keys=["fold","seed","origin"]
    cols=["mse","mae","low","high"]
    actual=frame.query("arm=='cuts'").set_index(keys).sort_index()[cols]
    expected=pd.read_csv(cuts/"origins.csv.gz").set_index(keys).sort_index()[cols]
    pd.testing.assert_frame_equal(actual,expected,check_exact=False,atol=1e-9,rtol=1e-9)
    path=dest/"origins.csv.gz"
    frame.query("arm=='free'").to_csv(path,index=False,compression=dict(method="gzip",mtime=0))
    files[path.as_posix()]=sha(path)
    files[(dest/"selection.json").as_posix()]=sha(dest/"selection.json")
    write(dest/"evaluation.json",dict(files=files,max_replay_error=float((actual-expected).abs().max().max())))
    print(task,"all boundaries free, matched replay passed",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tasks",nargs="+",choices=ALL)
    torch.set_num_threads(1)
    with threadpool_limits(limits=1,user_api="blas"):
        for task in parser.parse_args().tasks:
            run(task)
