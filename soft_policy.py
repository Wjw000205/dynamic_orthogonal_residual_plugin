"""Transfer out-of-fit sufficient statistics into this month's fixed orthogonal groups."""
import copy
import numpy as np
import torch

from gain_policy import moments,robust,make_plan,change

FIELDS=("low","high","power_low","power_high")
AGES=np.array([1.,.7,.49])
PRIOR_CAP=5.


def support(ticks,horizon=96):
    """Maximum disjoint label spans. A weight proxy, not an independence assumption."""
    if len(ticks)==0:
        return 0
    if np.any(np.diff(ticks)<=0):
        raise ValueError("Calibration origins must be strictly ordered")
    end,count=ticks[0],0
    for start in ticks:
        if start>=end:
            end=start+horizon
            count+=1
    return count


def statistics(a,p):
    low,high=moments(a,p)
    z=p[..., :8].permute(1,2,0,3)
    return low,high,(z.mT@z)/(96*len(a)),p[...,8:].square().mean(0)/96


def optimum(d,v):
    """Maximize g(alpha)=alpha*d+alpha*(1-alpha)*v on [0,1]."""
    v=np.maximum(v,0.)
    alpha=np.clip(np.divide(d+v,2*v,out=np.zeros_like(v,dtype=float),where=v>1e-18),0.,1.)
    return alpha,alpha*(d+(1-alpha)*v)


def history(previous):
    """Most recent first. Transfer matrices in the common DCT frame, never slot labels."""
    if len(previous)>len(AGES):
        raise ValueError("Expected up to three earlier months")
    n=sum(age*float(np.sum(m["support"][:4])) for age,m in zip(AGES,previous))
    if not n:
        return None,0.
    prior={}
    for k in FIELDS:
        prior[k]=sum(age*np.tensordot(m["support"][:4],m[k][:4],axes=1)
                     for age,m in zip(AGES,previous))/n
    return prior,min(n,PRIOR_CAP)


def pool(current,c,count,prior,weight):
    weights=current["support"][:count]
    total=float(weights.sum())+weight
    out={}
    for k in FIELDS:
        value=np.tensordot(weights,current[k][:count,c],axes=1)
        if weight:
            value+=weight*prior[k][c]
        out[k]=value/total if total else np.zeros_like(value)
    return out


def diagonal(frame,stats):
    result=[]
    for low,high in (("low","high"),("power_low","power_high")):
        rotated=frame.T@stats[low]@frame
        result.append(np.concatenate((np.diagonal(rotated,axis1=-2,axis2=-1),stats[high]),axis=-1))
    return np.stack(result)


def binary(plan,always=False):
    p=copy.deepcopy(plan)
    for g in p["groups"]:
        g["enabled"]=bool(g["action"]) if always else g["enabled"]
        g["alpha"]=float(g["enabled"])
    return p


def refine(plan,match,scale,*,keep=False,limit=7,unit_choice=False,unit_scale=False):
    """Select using older evidence; the most recent period can change only the scale."""
    q=np.asarray(plan["q"])
    selection,calibration=diagonal(q,match),diagonal(q,scale)
    result=[]
    for g in plan["groups"]:
        d,v=selection[:,:limit,g["cols"]].sum(-1)
        score=d if unit_choice else optimum(d,v)[1]
        j=g["action"] if keep else int(np.argmax(score))
        last_d,last_v=calibration[:,j,g["cols"]].sum(-1)
        a=float(last_d>0) if unit_scale else float(optimum(last_d,last_v)[0])
        if j==0:
            a=0.
        # Original period gains described the v1 action and are not reused as the new action's gains.
        result.append(dict(cols=g["cols"],band=g["band"],original_action=g["action"],action=j,
                           enabled=a>0.,alpha=a,selection_gain=float(score[j]),d=float(last_d),v=float(last_v)))
    return dict(q=plan["q"],groups=result)


def masked(current,count):
    result={k:v.copy() for k,v in current.items()}
    for v in result.values():
        v[count:]=0
    return result


def plans(current,previous,stress=True):
    prior,weight=history(previous)
    out={}
    for c in range(current["low"].shape[1]):
        target={}
        for prefix,count in ([("",4),("drop_last_",3),("only_first_",1),("empty_",0)] if stress else [("",4)]):
            data=current if count==4 else masked(current,count)
            periods=data["low"][:4,c],data["high"][:4,c]
            adjusted=robust(periods[0][:3],periods[1][:3])
            def original(**kwargs):
                return make_plan(*adjusted,periods,**kwargs)
            dynamic=original()
            match,scale=[pool(data,c,n,prior,weight) for n in (3,4)]
            local=[pool(data,c,n,None,0.) for n in (3,4)]
            target[prefix+"dynamic"]=binary(dynamic)
            target[prefix+"soft"]=refine(dynamic,match,scale)
            target[prefix+"soft_local"]=refine(dynamic,*local)
            if prefix:
                continue
            fixed=original(mode="fixed",fine_high=False)
            legacy=make_plan(data["low"][4,c],data["high"][4,c],periods,mode="fixed",
                             limit=5,gated=False,use_high=False)
            target.update(fixed=binary(fixed),no_gate=binary(dynamic,True),fixed_no_gate=binary(fixed,True),
                          ridge_only=binary(original(limit=5)),legacy_fixed4=binary(legacy),
                          soft_fixed=refine(fixed,match,scale),scale_only=refine(dynamic,*local,keep=True),
                          scale_prior=refine(dynamic,match,scale,keep=True),
                          binary_match=refine(dynamic,match,scale,unit_choice=True,unit_scale=True),
                          same_match_binary=refine(dynamic,match,scale,unit_scale=True),
                          soft_ridge=refine(dynamic,match,scale,limit=5))
            low=copy.deepcopy(target["soft"])
            for group in low["groups"]:
                if group["band"]!="low":
                    group.update(alpha=0.,enabled=False)
            target["soft_low"]=low
        for name,plan in target.items():
            out.setdefault(name,[]).append(plan)
    return out
