"""Period-wise gain operators, risk adjustment, constrained grouping and independent gates."""
import copy
import numpy as np
import torch

from audit_rotation_bound import feasible
from orthogonal_bands import cosine_basis,low_moments

HIGH=((8,16),(16,32),(32,96))
FIXED=((0,1),(1,2),(2,3),(3,8))


def moments(a,p):
    """Target [N,C,96], experts [N,C,J,96]. Low symmetric operators and upper-band diagonals."""
    n=len(a)
    if not n:
        raise ValueError("Use explicit zero evidence for missing periods")
    u=a[:,:,:8].permute(1,0,2)[:,None]
    v=p[:,:,:,:8].permute(1,2,0,3)
    d=(u.mT@v+v.mT@u-v.mT@v)/(96*n)
    h=((2*a[:, :, None,8:]-p[...,8:])*p[...,8:]).mean(0)/96
    return (d+d.mT)*.5,h


def robust(low,high):
    """Equal-period mean less a directional instability penalty, with diagonal shrinkage."""
    m=low.mean(0)
    diff=low-m
    w,q=np.linalg.eigh((diff@diff).mean(0))
    root=(q*np.sqrt(w.clip(min=0))[...,None,:])@q.swapaxes(-1,-2)
    v=m-.35*root
    return .5*(v+v*np.eye(8)),high.mean(0)-.35*high.std(0)


def make_plan(low,high,periods,mode="rotate",fine_high=True,gated=True,limit=7,
              use_high=True,seed=0):
    """A complete orthogonal frame for one channel. Merge equal expert IDs within each adaptive band."""
    low,high=low[:limit],high[:limit]
    if mode=="rotate":
        q,actions=feasible(low,np.random.default_rng(seed))
    else:
        q=np.eye(8)
        if mode=="semantic":
            groups=low_moments(96,8)
            q=(cosine_basis(96)[:,:8].T@torch.cat(list(groups.values())[:-1],1)).numpy()
        scores=(q.T@low@q).diagonal(axis1=-2,axis2=-1)
        actions=np.zeros(8,dtype=int)
        blocks=FIXED if mode in ("fixed","semantic") else [(0,8)] if mode=="joint" else [(i,i+1) for i in range(8)]
        for left,right in blocks:
            actions[left:right]=scores[:,left:right].sum(1).argmax()
    observed_low,observed_high=periods
    gains=np.concatenate(((q.T@observed_low@q).diagonal(axis1=-2,axis2=-1),observed_high),axis=-1)
    parts=[]
    def add(cols,action,band):
        j=int(action)
        cols=list(map(int,cols))
        hist=gains[:,j,:][:,cols].sum(1)
        stable=hist[:3].mean()>0 and (hist[:3]>0).sum()>=2 and hist[3]>0
        parts.append(dict(cols=cols,action=j,band=band,periods=hist.tolist(),
                          enabled=bool(j and (not gated or stable))))
    if mode in ("fixed","semantic","joint"):
        for left,right in blocks:
            add(range(left,right),actions[left],"low")
    else:
        for j in np.unique(actions):
            add(np.flatnonzero(actions==j),j,"low")
    for left,right in HIGH:
        label=f"{left}-{right-1}"
        scores=high[:,left-8:right-8]
        if not use_high:
            add(range(left,right),0,label)
        elif fine_high:
            selected=scores.argmax(0)
            for j in np.unique(selected):
                add(left+np.flatnonzero(selected==j),j,label)
        else:
            add(range(left,right),scores.sum(1).argmax(),label)
    return dict(q=q.tolist(),groups=parts)


def change(plan,gate=None,bands=None):
    out=copy.deepcopy(plan)
    for group in out["groups"]:
        if gate is False:
            group["enabled"]=bool(group["action"])
        if bands=="low" and group["band"]!="low" or bands=="high" and group["band"]=="low":
            group["enabled"]=False
    return out


def channel_plans(low,high,legacy_low,legacy_high,legacy_rng=None):
    periods=low,high
    def plan(pair,**kw):
        return make_plan(*pair,periods,**kw)
    adj=robust(low[:3],high[:3])
    mean=low[:3].mean(0),high[:3].mean(0)
    old=legacy_low,legacy_high
    p=dict(dynamic=plan(adj),fixed=plan(adj,mode="fixed",fine_high=False),
           fixed_low_fine_high=plan(adj,mode="fixed"),diagonal=plan(adj,mode="diagonal"),
           single=plan((low[2],high[2])),no_penalty=plan(mean),ridge_only=plan(adj,limit=5),
           legacy_fixed4=plan(old,mode="fixed",limit=5,gated=False,use_high=False),
           legacy_semantic=plan(old,mode="semantic",limit=5,gated=False,use_high=False),
           legacy_high=plan(old,mode="semantic",limit=5,gated=False,fine_high=False),
           legacy_joint=plan(old,mode="joint",limit=5,gated=False,use_high=False),
           legacy_rotation=plan(old,limit=5,gated=False,use_high=False,seed=legacy_rng if legacy_rng is not None else 0))
    p.update(low_only=change(p["dynamic"],bands="low"),high_only=change(p["dynamic"],bands="high"),
             ridge_low=change(p["ridge_only"],bands="low"),fixed_low=change(p["fixed"],bands="low"),
             no_gate=change(p["dynamic"],gate=False),single_no_gate=change(p["single"],gate=False),
             fixed_no_gate=change(p["fixed"],gate=False),mean_no_gate=change(p["no_penalty"],gate=False),
             low_no_gate=change(p["dynamic"],gate=False,bands="low"),
             fixed_low_no_gate=change(p["fixed"],gate=False,bands="low"))
    return p
