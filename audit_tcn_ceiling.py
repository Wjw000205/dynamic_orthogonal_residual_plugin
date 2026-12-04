"""Exact monthly projection oracle for the frozen level/shape TCN pair, without changing U."""
import numpy as np
import pandas as pd
import torch

from audit_split_partitions import ROOT,OUT,PLAN,build,partition,geometry,folds
from native import sha,write
from oci_runtime import Model
from oci_study import DEVICE,read
from replay_adaptive import Archive
from summarize_adaptive import paired_intervals,seed_effects
from train_weather_split import anchor_path

DEST = OUT/"ceiling"
NAMES = ["whole","two_groups","arbitrary"]


def projectors(d):
    """All matrices are in padded [level,shape...] coordinates, truncated to valid rank."""
    r = d.shape[-1]
    eye = np.eye(r)
    whole = eye*(np.trace(d,axis1=-2,axis2=-1)>0)[...,None,None]
    diag = d.diagonal(axis1=-2,axis2=-1)
    keep = np.concatenate((diag[...,:1]>0,np.repeat(diag[...,1:].sum(-1,keepdims=True)>0,r-1,-1)),-1)
    two = eye*keep[...,None,:]
    w,v = np.linalg.eigh(d)
    opt = (v*(w>0)[...,None,:])@v.swapaxes(-2,-1)
    return np.stack((whole,two,opt),1)


def matrices(target,pred):
    # [origin,channel,rank] -> per-channel observed gain operators
    a,p = target.transpose(1,0,2),pred.transpose(1,0,2)
    return (a.transpose(0,2,1)@p+p.transpose(0,2,1)@a-p.transpose(0,2,1)@p)/(96*len(target))


def records(t,fold,part,table,anchor,net):
    ids = t.indices(fold,part)
    out = []
    for i in range(0,len(ids),48):
        x,b,y,g = t.batch(ids[i:i+48])
        geo = geometry(table,g.state)
        p = net(anchor.encoder(x,b),geo).double()
        e = y.double()-b
        a = geo.columns().double().mT@e
        out.append((g.state,e.square().mean((1,2)),a.mT,p.mT))
    return (t.ticks[ids],*[torch.cat(parts).cpu().numpy() for parts in zip(*out)])


def evaluate(t,fold,seed,table):
    path = ROOT/"partitions"/fold/str(seed)/"level_tcn.pt"
    assert sha(path)==read(ROOT/"partition_lock.json")[path.as_posix()]
    net = build("level_tcn",seed).eval()
    net.load_state_dict(torch.load(path,map_location=DEVICE,weights_only=True)["pair"])
    anchor = Model.load(anchor_path(seed)).to(DEVICE)
    _,ss,_,sa,sp = records(t,fold,"select",table,anchor,net)
    ranks = (table[1]>=0).sum(1).tolist()
    history = {}
    for state,r in enumerate(ranks):
        if not r:
            continue
        take = ss==state
        # Unknown routes: no correction. Fix this before looking at future scores.
        d = matrices(sa[take,:,:r],sp[take,:,:r]) if take.any() else np.zeros((21,r,r))
        history[state] = [projectors(d.mean(0,keepdims=True)),projectors(d)]
    ids,states,base,a,p = records(t,fold,"evaluation",table,anchor,net)
    scores,summary = [],[]
    for state in np.unique(states):
        r = ranks[state]
        take = states==state
        y,v = a[take,:,:r],p[take,:,:r]
        d = matrices(y,v)
        gains = {"base":np.zeros(take.sum()),"unchanged":((2*y-v)*v).sum(2).mean(1)/96}
        for j,scope in enumerate(("pooled","channel")):
            op = d.mean(0,keepdims=True) if j==0 else d
            oracle = projectors(op)
            for label,projs in [("history",history[state][j]),("oracle",oracle)]:
                for k,name in enumerate(NAMES):
                    q = projs[:,k]
                    b = np.einsum("cij,ncj->nci",np.broadcast_to(q,d.shape),v)
                    key = "_".join((label,scope,name))
                    g = ((2*y-b)*b).sum(2).mean(1)/96
                    np.testing.assert_allclose(g.mean(),(q*op).sum((1,2)).mean(),atol=1e-11)
                    if label=="oracle" and name=="arbitrary":
                        np.testing.assert_allclose(g.mean(),np.maximum(0,np.linalg.eigvalsh(op)).sum(1).mean(),atol=1e-11)
                    gains[key] = g
                    summary.append(dict(fold=fold,seed=seed,state=state,arm=key,select_n=int((ss==state).sum()),
                        n=int(take.sum()),rank=r,active=np.trace(q,axis1=-2,axis2=-1).mean(),gain=g.mean()))
        for arm,g in gains.items():
            scores.append(pd.DataFrame(dict(fold=fold,seed=seed,origin=ids[take],arm=arm,mse=base[take]-g)))
    return pd.concat(scores,ignore_index=True),summary


@torch.inference_mode()
def main():
    DEST.mkdir(exist_ok=True,parents=True)
    t = Archive()
    table = partition(t.bank,"level")
    panels,rows = [],[]
    for fold in folds():
        for seed in PLAN["seeds"]:
            scores,info = evaluate(t,fold,seed,table)
            panels.append(scores)
            rows.extend(info)
        print(fold,flush=True)
    df = pd.concat(panels,ignore_index=True)
    def agg(keys):
        return df.groupby(keys+["arm"],as_index=False).agg(n_origins=("origin","nunique"),mse=("mse","mean"))
    monthly,seed,summary = agg(["fold","seed"]),agg(["seed"]),agg([])
    ref = pd.read_csv(ROOT/"partition_monthly.csv").query("arm=='level_tcn'").set_index(["fold","seed"]).mse.sort_index()
    np.testing.assert_allclose(monthly.query("arm=='unchanged'").set_index(["fold","seed"]).mse.sort_index(),ref,atol=2e-6,rtol=0)
    pairs = []
    for scope in ("pooled","channel"):
        prefix = "history_"+scope+"_"
        pairs.extend([(prefix+"arbitrary",prefix+"whole","mse"),(prefix+"arbitrary",prefix+"two_groups","mse"),
                      (prefix+"arbitrary","unchanged","mse"),(prefix+"two_groups","unchanged","mse")])
    effects = seed_effects(monthly,seed,pairs)
    ci,_ = paired_intervals(df.assign(mae=np.nan),pairs,effects)
    for name,frame in [("monthly",monthly),("by_seed",seed),("summary",summary),("states",pd.DataFrame(rows)),
                       ("paired",ci.drop(columns="primary"))]:
        frame.to_csv(DEST/("tcn_"+name+".csv"),index=False)
    df.to_csv(DEST/"tcn_origins.csv.gz",index=False,compression=dict(method="gzip",mtime=0))
    write(DEST/"tcn_check.json",dict(source=sha(__file__),parent=sha(ROOT/"partition_lock.json"),
                                  timeline=sha(OUT/"timeline.json"),reference_max_abs=float(
                                  np.max(abs(monthly.query("arm=='unchanged'").set_index(["fold","seed"]).mse.sort_index()-ref)))))
    print(summary.to_string(index=False))


if __name__=="__main__":
    main()
