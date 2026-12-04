"""Frequency-specific attenuation using period influence, sign stability and recent reversal."""
from itertools import combinations

import numpy as np

from soft_policy import AGES,PRIOR_CAP,optimum

FEATURES=("intercept","uncertainty","instability","reversal")
PRIOR=np.array([0.,.15,.15,.10])
VARIANTS={
    "cal":(True,True,(0,1,2,3)),
    "constant":(False,False,(0,)),
    "pooled":(False,True,(0,1,2,3)),
    "bands":(True,False,(0,1,2,3)),
    "no_uncertainty":(True,True,(0,2,3)),
    "no_stability":(True,True,(0,1)),
    "constant_by_expert":(True,True,(0,)),
}


def period_weights(current,previous):
    """Keep the v2 transfer weights fixed when assessing each period's influence."""
    if len(previous)>3:
        raise ValueError("At most three past months")
    past=np.array([w*m["support"][:4] for w,m in zip(AGES,previous)],dtype=float).ravel()
    if past.sum()>PRIOR_CAP:
        past*=PRIOR_CAP/past.sum()
    return np.r_[current["support"][:4],past]


def signals(d,v,weight):
    """One group's statistics, current periods first, historical months newest first.

    d is the full-strength mean gain. v is the mean predicted energy. The
    jackknife measures sensitivity to dropping a time block, not a Gaussian CI.
    """
    d,v,w=map(lambda z:np.asarray(z,dtype=float),(d,v,weight))
    if d.ndim!=1 or d.shape!=v.shape or w.shape!=d.shape or np.any(w<0) or not np.isfinite([d,v,w]).all():
        raise ValueError("Invalid period evidence")
    recent=np.flatnonzero(w[:4]>0)
    keep=w>0
    n=int(keep.sum())
    if not n:
        return 0.,np.array([1.,1.,1.,1.])
    v=np.maximum(v,0.)
    w=w/w.sum()
    mean_d,mean_v=w@d,w@v
    a=float(optimum(mean_d,mean_v)[0])
    if n==1:
        uncertainty=1.
    else:
        denom=1.-w[keep]
        jack=optimum((mean_d-w[keep]*d[keep])/denom,(mean_v-w[keep]*v[keep])/denom)[0]
        spread=np.sqrt((n-1.)/n*np.sum((jack-jack.mean())**2))
        uncertainty=min(1.,float(spread)/max(a,.1))
    gain=a*(d+(1.-a)*v)
    instability=float(np.clip(w@(gain<=0),0.,1.))
    reversal=instability
    if len(recent):
        i=recent[-1]
        if a*v[i]>1e-18:
            reversal=float(np.clip(1.-(d[i]+v[i])/(a*v[i]),0.,1.))
    return a,np.array([1.,uncertainty,instability,reversal])


def describe(target,channel,current,previous):
    """Project old DCT moments into the current basis before comparing periods."""
    w=period_weights(current,previous)
    q=np.asarray(target["q"])
    matrices=[]
    for low,high in (("low","high"),("power_low","power_high")):
        l=np.concatenate([m[low][:4,channel] for m in [current,*previous]])
        h=np.concatenate([m[high][:4,channel] for m in [current,*previous]])
        matrices.append(np.concatenate(((q.T@l@q).diagonal(axis1=-2,axis2=-1),h),axis=-1))
    rows=[]
    for g in target["groups"]:
        d,v=[m[:,g["action"],:][:,g["cols"]].sum(1) for m in matrices]
        a,x=signals(d,v,w)
        if abs(a-g["alpha"])>1e-7:
            raise ArithmeticError(f"Prior alpha differs from locked v2 decision: {a}, {g['alpha']}")
        rows.append(dict(band_class="low" if g["band"]=="low" else "high",action=g["action"],
                         alpha_before=g["alpha"],**dict(zip(FEATURES,x.tolist()))))
    return rows


def simple_qp(h,b):
    """Minimize beta' H beta - 2 b' beta on beta>=0, sum(beta)<=1.

    Four features suffice to enumerate faces, including the sum constraint.
    H is positive definite from the regularizer.
    """
    n=len(b)
    best=np.zeros(n)
    loss=0.
    for k in range(1,n+1):
        for subset in combinations(range(n),k):
            ix=list(subset)
            sub=h[np.ix_(ix,ix)]
            free=np.linalg.solve(sub,b[ix])
            normal=np.linalg.solve(sub,np.ones(k))
            for candidate in (free,free-normal*((free.sum()-1.)/normal.sum())):
                if candidate.min() < -1e-10 or candidate.sum()>1+1e-10:
                    continue
                beta=np.zeros(n)
                beta[ix]=np.maximum(0.,candidate)
                beta/=max(1.,beta.sum())
                val=beta@h@beta-2*b@beta
                if val<loss:
                    best,loss=beta,float(val)
    return best


def fit_beta(rows,indices,prior,penalty):
    """Out-of-fit risk for final strength a*(1-x beta), with ridge pull toward prior."""
    if len(rows)==0 or penalty<=0:
        beta=np.zeros(4)
        beta[list(indices)]=prior[list(indices)]
        return beta
    x=rows[[FEATURES[i] for i in indices]].to_numpy()
    energy=rows["weighted_energy"].to_numpy()
    cross=rows["weighted_cross"].to_numpy()
    h=x.T@(energy[:,None]*x)+penalty*np.eye(len(indices))
    b=x.T@(energy-cross)+penalty*prior[list(indices)]
    beta=np.zeros(4)
    beta[list(indices)]=simple_qp(h,b)
    return beta


def fit_model(rows,variant):
    by_band,by_expert,indices=VARIANTS[variant]
    result={}
    for band in (("low","high") if by_band else ("all",)):
        group=rows[rows.band_class==band] if by_band else rows
        energy=group.weighted_energy.sum()
        parent=fit_beta(group,indices,PRIOR,.005*energy)
        result[band]={"parent":parent.tolist()}
        if by_expert:
            for j in range(1,7):
                part=group[group.action==j]
                result[band][str(j)]=fit_beta(part,indices,parent,.05*energy).tolist()
    return result


def apply(target,features,model,only=None):
    groups=[]
    if len(features)!=len(target["groups"]):
        raise ValueError("Wrong group features")
    for g,row in zip(target["groups"],features):
        band=row["band_class"]
        weights=model[band] if band in model else model["all"]
        beta=weights.get(str(g["action"]),weights["parent"])
        factor=float(np.clip(1.-np.dot(beta,[row[k] for k in FEATURES]),0.,1.))
        if only is not None and only!=band:
            factor=1.
        a=g["alpha"]*factor
        groups.append(dict(g,alpha_before=g["alpha"],alpha=a,enabled=a>0.,attenuation=factor,
                           **{k:row[k] for k in FEATURES[1:]}))
    return dict(q=target["q"],groups=groups)
