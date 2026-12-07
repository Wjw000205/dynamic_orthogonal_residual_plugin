"""Variable contiguous orthogonal partitions and group-specific online decisions."""
import numpy as np

from online_policy import H, settled, strengths
from soft_policy import optimum

FIXED=(0,1,2,3,8,16,32,96)
LEFT,RIGHT=np.triu_indices(H+1,1)
PENALTY=.5


def periods(current,previous,c,final=False):
    """Return period x expert x DCT moments and weights. Prior months newest first."""
    if len(previous)>3:
        raise ValueError("Too many prior periods")
    records=[(current,slice(0,4 if final else 2))]+[(m,slice(0,4)) for m in previous]
    weights=[np.array(m["support"][s],dtype=float) for m,s in records]
    old=sum(.7**i*w.sum() for i,w in enumerate(weights[1:]))
    for i,w in enumerate(weights[1:]):
        w*=.7**i*min(1.,5/max(old,1e-15))
    w=np.concatenate(weights)
    def extract(prefix):
        return np.concatenate([np.concatenate((m[prefix+"low"][s,c].diagonal(axis1=-2,axis2=-1),
                                                m[prefix+"high"][s,c]),axis=-1) for m,s in records])
    keep=w>0
    return extract("")[keep],extract("power_")[keep],w[keep]


def sums(x,left=LEFT,right=RIGHT):
    p=np.concatenate((np.zeros((*x.shape[:-1],1)),x.cumsum(axis=-1)),axis=-1)
    return p[...,right]-p[...,left]


def pooled(d,v,w):
    if len(w)==0:
        return np.zeros(d.shape[1:]),np.zeros(v.shape[1:])
    return np.average(d,axis=0,weights=w),np.maximum(0.,np.average(v,axis=0,weights=w))


def interval_scores(d,v,w):
    """Assess the held-out gain of each expert at every interval. No slot parameters."""
    d,v=sums(d),np.maximum(0.,sums(v))
    mean_d,mean_v=pooled(d,v,w)
    _,in_sample=optimum(mean_d,mean_v)
    if len(w)<2:
        return in_sample,in_sample,in_sample,1.
    w=w/w.sum()
    mean=np.zeros_like(mean_d)
    gains=[]
    for i,weight in enumerate(w):
        a,_=optimum((mean_d-weight*d[i])/(1-weight),
                    np.maximum(0.,(mean_v-weight*v[i])/(1-weight)))
        val=a*(d[i]+(1-a)*v[i])
        gains.append(val)
        mean+=weight*val
    downside=np.sqrt(sum(weight*np.minimum(val-mean,0.)**2 for weight,val in zip(w,gains)))
    return mean-PENALTY*downside,mean,in_sample,1./(w@w)


def partition(values,fee=0.,count=None):
    """Exact additive segmentation. The unrestricted path permits every rank and K."""
    if values.shape!=LEFT.shape or not np.isfinite(values).all() or fee<0:
        raise ValueError("Invalid interval score or split charge")
    score=np.full((H+1,H+1),-np.inf)
    score[LEFT,RIGHT]=values-fee
    if count is None:
        best=np.full(H+1,-np.inf)
        best[0]=0.
        size=np.zeros(H+1,dtype=int)
        prev=np.zeros(H+1,dtype=int)
        for end in range(1,H+1):
            val=best[:end]+score[:end,end]
            choices=np.flatnonzero(val==val.max())
            start=choices[np.argmin(size[choices])]
            best[end],size[end],prev[end]=val[start],size[start]+1,start
        cuts=[H]
        while cuts[-1]:
            cuts.append(int(prev[cuts[-1]]))
        return cuts[::-1]
    if not 1<=count<=H:
        raise ValueError("Infeasible group count")
    best=np.full(H+1,-np.inf)
    best[0]=0.
    back=[]
    for _ in range(count):
        val=best[:,None]+score
        back.append(val.argmax(0))
        best=val.max(0)
    cuts=[H]
    for prev in reversed(back):
        cuts.append(int(prev[cuts[-1]]))
    return cuts[::-1]


def structures(current,previous,c):
    early=periods(current,previous,c)
    robust,mean,apparent,neff=interval_scores(*early)
    initial=pooled(*early)
    final=pooled(*periods(current,previous,c,final=True))
    index=np.zeros((H+1,H+1),int)
    index[LEFT,RIGHT]=np.arange(len(LEFT))
    out={}
    for name in ("adaptive","ridge","fixed","fixed_ridge","seven","unpenalized"):
        limit=5 if name in ("ridge","fixed_ridge") else 7
        score=(mean if name=="unpenalized" else robust)[:limit]
        single=apparent[:limit,RIGHT==LEFT+1].max(0)
        positive=single[single>1e-14]
        fee=float(PENALTY*np.median(positive)/np.sqrt(neff)) if len(positive) and name!="unpenalized" else 0.
        cuts=FIXED if name.startswith("fixed") else partition(score.max(0),fee,7 if name=="seven" else None)
        groups=[]
        for left,right in zip(cuts,cuts[1:]):
            idx=index[left,right]
            j=int(score[:,idx].argmax())
            def scale(moments):
                d,v=[x[j,left:right].sum() for x in moments]
                return float(optimum(d,v)[0]) if j else 0.
            groups.append(dict(cols=list(range(left,right)),action=j,alpha=scale(final),online=False,
                               gate_prior=scale(initial),score=float(score[j,idx]),held_out_gain=float(mean[j,idx])))
        out[name]=dict(groups=groups,split_fee=fee,effective_periods=float(neff))
    return out


def gate(ticks,prior,actions,cross,power):
    """Use only pre-evaluation periods. Return one update decision per flattened group."""
    shape=prior.shape
    if not len(ticks):
        return np.zeros(shape,bool),np.empty((0,*shape))
    mass=settled(ticks,np.ones(len(ticks)))
    active=mass>0
    if not active.any():
        return np.zeros(shape,bool),np.empty((0,*shape))
    online=strengths(prior,actions,settled(ticks,cross),settled(ticks,power),mass[:,None],"family")
    gain=(online-prior)*(2*cross-(online+prior)*power)/H
    t=ticks[active]
    bins=4*(t-t[0])//(t[-1]-t[0]+1)
    values=np.stack([gain[active][bins==i].mean(0) for i in np.unique(bins)])
    choose=((actions!=0)&(len(values)>=2)&((values>0).mean(0)>=.5)
            &(values.mean(0)-PENALTY*values.std(0)>0))
    return choose,values


def layout(targets):
    """Map each column to one group. Flatten groups across channels without padding."""
    groups=[]
    ids=[]
    for t in targets:
        cols=[]
        for g in t["groups"]:
            if not g["cols"]:
                raise ValueError("Empty group")
            cols.extend(g["cols"])
            ids.append(len(g["cols"]))
            groups.append(g)
        if cols!=list(range(H)):
            raise ValueError("Incomplete or overlapping DCT partition")
    owner=np.repeat(np.arange(len(groups)),ids).reshape(len(targets),H)
    return groups,owner


def moments(raw,target,owner):
    """Per-origin dot products and powers with each interval counted once."""
    starts=np.r_[0,1+np.flatnonzero(np.diff(owner.ravel()))]
    reduce=lambda x:np.add.reduceat(x.reshape(len(x),-1),starts,axis=1)
    return reduce(raw*target),reduce(raw*raw)


def decisions(targets,ticks,raw,target):
    groups,owner=layout(targets)
    prior=np.array([g["gate_prior"] for g in groups])
    actions=np.array([g["action"] for g in groups])
    use,values=gate(ticks,prior,actions,*moments(raw,target,owner))
    for j,g in enumerate(groups):
        g.update(online=bool(use[j]),validation_bins=values[:,j].tolist())


def replay(targets,ticks,raw,target):
    groups,owner=layout(targets)
    prior=np.array([g["alpha"] for g in groups])
    actions=np.array([g["action"] for g in groups])
    use=np.array([g["online"] for g in groups])
    cross,power=moments(raw,target,owner)
    mass=settled(ticks,np.ones(len(ticks)))
    w=np.broadcast_to(prior,cross.shape).copy()
    if use.any():
        w[:,use]=strengths(prior[use],actions[use],settled(ticks,cross[:,use]),
                           settled(ticks,power[:,use]),mass[:,None],"family")
    return w,cross,power
