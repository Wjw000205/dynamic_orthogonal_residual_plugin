"""Forward validation of candidate experts and continuous delayed feedback in each group."""
import copy
import numpy as np

from k_policy import gate, layout, moments, periods, pooled, sums
from online_policy import H, settled, strengths
from soft_policy import optimum, support

DEFAULT=.75
PSEUDO=4.
RISK=.5
ARMS=("adaptive","blend_only","match_only","blend","always","static","constant","ridge_blend","unscreened")
FRACTIONS={"static":0.,"always":1.,"constant":DEFAULT}


def split_high(target):
    """Sensitivity arm only. No new boundary is imposed on the primary model."""
    gs=[]
    for g in target["groups"]:
        for cols in ([i for i in g["cols"] if i<32],[i for i in g["cols"] if i>=32]):
            if cols:
                gs.append(dict(g,cols=cols))
    return dict(groups=gs)


def projected(record,c,left,right):
    """Re-express historical evidence on current contiguous intervals, never by slot ID."""
    def values(prefix):
        d=np.concatenate((record[prefix+"low"][:4,c].diagonal(axis1=-2,axis2=-1),
                          record[prefix+"high"][:4,c]),axis=-1)
        return sums(d,left,right)
    return values(""),np.maximum(0.,values("power_")),np.asarray(record["support"][:4],float)


def forward_block(d,v,w):
    """Predict p2 from earlier periods, then p3 from p0..p2. No target-period scale fit."""
    gains=np.zeros(d.shape[1:],float)
    total=0.
    for j in (2,3):
        if w[j]<=0 or w[:j].sum()<=0:
            continue
        a,_=optimum(*pooled(d[:j],v[:j],w[:j]))
        gains+=w[j]*a*(d[j]+(1-a)*v[j])
        total+=w[j]
    return gains/max(total,1.),total


def robust(x,w):
    mean=np.average(x,axis=0,weights=w)
    downside=np.sqrt(np.average(np.minimum(x-mean,0.)**2,axis=0,weights=w))
    return mean-RISK*downside


def rank_candidates(blocks,weights,fallback):
    """Inputs [time,expert,group], newest first. Positive margin vs same ridge on same blocks."""
    valid=weights>0
    if not valid.any():
        ridge=fallback[:5].argmax(0)
        return ridge,ridge,ridge,np.zeros_like(fallback,dtype=bool),fallback,np.zeros_like(fallback)
    x,w=blocks[valid],weights[valid]
    score=robust(x,w)
    ridge=score[:5].argmax(0)
    diff=x-x[:,ridge,np.arange(len(ridge))][:,None,:]
    margin=robust(diff,w)
    eligible=((len(x)>=2)&valid[0]&(diff[0]>0)&((diff>0).mean(0)>.5)&(margin>0))
    eligible[:5]=True
    selected=np.where(eligible,score,-np.inf).argmax(0)
    return selected,ridge,score.argmax(0),eligible,score,margin


def rematch(t,current,previous,c):
    left=np.array([g["cols"][0] for g in t["groups"]])
    right=np.array([g["cols"][-1]+1 for g in t["groups"]])
    data=[projected(r,c,left,right) for r in [current,*previous]]
    gains,counts=zip(*(forward_block(*r) for r in data))
    weights=np.minimum(counts,5.)*.7**np.arange(len(data))
    early=periods(current,previous,c)
    final=periods(current,previous,c,final=True)
    def estimates(parts):
        d,v=pooled(*parts)
        return optimum(sums(d,left,right),np.maximum(0.,sums(v,left,right)))
    start,_=estimates(early)
    deploy,_=estimates(final)
    # If all validation periods are absent, reproduce the early leave-period-out ridge score.
    fallback=np.zeros_like(start)
    if not weights.any():
        d,v,w=early
        d,v=sums(d,left,right),np.maximum(0.,sums(v,left,right))
        if len(w)<2:
            fallback=optimum(*pooled(d,v,w))[1]
        else:
            vals=[]
            for k in range(len(w)):
                keep=np.arange(len(w))!=k
                a,_=optimum(*pooled(d[keep],v[keep],w[keep]))
                vals.append(a*(d[k]+(1-a)*v[k]))
            fallback=robust(np.asarray(vals),w)
    selected,ridge,unscreened,eligible,score,margin=rank_candidates(np.stack(gains),weights,fallback)
    outputs={}
    for name,choices in (("new",selected),("ridge",ridge),("unscreened",unscreened)):
        groups=[]
        for i,(old,j) in enumerate(zip(t["groups"],choices)):
            groups.append(dict(cols=old["cols"],original_action=old["action"],action=int(j),
                gate_prior=float(start[j,i]),alpha=float(deploy[j,i]),ridge_action=int(ridge[i]),
                unscreened_action=int(unscreened[i]),neural_pass=eligible[5:,i].tolist(),
                neural_margin=margin[5:,i].tolist(),forward_score=score[:,i].tolist(),
                block_gain=[v[:,i].tolist() for v in gains],block_weight=weights.tolist()))
        outputs[name]=dict(groups=groups)
    return outputs


def live(ticks,prior,action,cross,power):
    mass=settled(ticks,np.ones(len(ticks)))
    w=strengths(prior,action,settled(ticks,cross),settled(ticks,power),mass[:,None],"family")
    return w,mass


def estimate_fraction(ticks,prior,action,cross,power):
    """Minimize squared risk along the static-to-online displacement, then pool toward .75."""
    best=np.full(len(prior),DEFAULT)
    weight=np.zeros(len(prior))
    count=0
    if len(ticks):
        online,mass=live(ticks,prior,action,cross,power)
        count=support(ticks[mass>0])
        delta=online-prior
        numerator=(delta*(cross-prior*power)).sum(0)
        energy=(delta**2*power).sum(0)
        best=np.clip(np.divide(numerator,energy,out=best,where=energy>1e-18),0.,1.)
        weight=np.where(energy>1e-18,count/(count+PSEUDO),0.)
    fraction=DEFAULT+weight*(best-DEFAULT)
    return np.where(action==0,0.,fraction),best,int(count)


def calibrate(targets,ticks,raw,target):
    groups,owner=layout(targets)
    prior=np.asarray([g["gate_prior"] for g in groups])
    action=np.asarray([g["action"] for g in groups])
    if len(ticks):
        cross,power=moments(raw,target,owner)
    else:
        cross=power=np.empty((0,len(groups)))
    hard,_=gate(ticks,prior,action,cross,power)
    fraction,best,count=estimate_fraction(ticks,prior,action,cross,power)
    for i,g in enumerate(groups):
        g.update(hard=bool(hard[i]),blend=float(fraction[i]),raw_optimum=float(best[i]),support=count)
        g.pop("online",None)
    return targets


def variant(targets,mode):
    out=copy.deepcopy(targets)
    for t in out:
        for g in t["groups"]:
            value=float(g["hard"]) if mode=="hard" else FRACTIONS[mode]
            g["blend"]=value if g["action"] else 0.
    return out


def replay(targets,ticks,raw,target):
    groups,owner=layout(targets)
    prior=np.asarray([g["alpha"] for g in groups])
    action=np.asarray([g["action"] for g in groups])
    mix=np.asarray([g["blend"] for g in groups])
    cross,power=moments(raw,target,owner)
    online,mass=live(ticks,prior,action,cross,power)
    w=prior+mix*(online-prior)
    if not np.isfinite(w).all() or w.min()<-1e-14 or w.max()>1+1e-14:
        raise ArithmeticError("Invalid convex blend")
    return w,online,cross,power
