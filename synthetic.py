"""Controlled geometry recovery with legally observed latents and fixed candidate functions."""
import itertools
from pathlib import Path
import numpy as np
from sklearn.cluster import KMeans
from geometry import Moments, solve
from native import write


def samples(rng,n,rank,axes,*,observable=True,dynamic=True,shift=.5,signal=1.,noise=1.,
            complement=True,noise_shift=False):
    h=axes.shape[0]
    state=(rng.random(n)<shift).astype(int)
    z=rng.normal(size=(n,4))
    x=np.column_stack([state+rng.normal(0,.02,n) if observable else rng.normal(0,1,n),z])
    branch=np.arange(rank)%3 if complement else np.zeros(rank,dtype=int)
    m=np.zeros((n,3,h,1))
    truth=np.zeros((n,h))
    for a in range(rank):
        idx=a+4*state if dynamic else np.full(n,a)
        truth+=signal*x[:,a+1,None]*axes[:,idx].T
        # The predictor observes its own z-view, but is intentionally blind to state.
        m[:,branch[a],:,0]+=signal*x[:,a+1,None]*(axes[:,a]+(axes[:,a+4] if dynamic else 0))
    # Distractor is predictable by the candidates but uncorrelated with the target.
    for k in range(3):
        m[:,k,:,0]+=.3*np.sin(x[:,(k+1)%4+1,None])*axes[:,8+k]
    noise_axis=11+(state if noise_shift else 0*state)
    error=noise*rng.normal(size=(n,1))*axes[:,noise_axis].T
    r=(truth+error+.02*rng.normal(size=truth.shape))[:,:,None]
    return x,state,r,m


def scenario(rank,**kw):
    rng=np.random.default_rng(2027)
    h=24
    axes=np.linalg.qr(rng.normal(size=(h,h)))[0]
    train_p=kw.pop("train_p",.5)
    test_p=kw.pop("test_p",.5)
    samples_per=kw.pop("geom_n",1024)
    def draw(n,p):
        return samples(rng,n,rank,axes,shift=p,**kw)
    fit=draw(768,train_p)
    # Only a legal coarse observation is used for routing.
    km=KMeans(n_clusters=2,n_init=10,random_state=2027).fit(fit[0][:,:1])
    def route(x):
        return 1+km.predict(x[:,:1])
    x,s,r,m=draw(samples_per,train_p)
    g=route(x)
    moments=[]
    for i in range(3):
        op=Moments(h)
        subset=np.ones(len(r),bool) if i==0 else g==i
        for sl in np.array_split(np.flatnonzero(subset),max(1,len(r)//64)):
            op.add(r[sl],m[sl])
        moments.append(op)
    base=moments[0]
    tau=.001*base.energy/base.n
    groups=[]
    diagnoses=[]
    for i,op in enumerate(moments):
        if i and op.n<64:
            groups.append(groups[0])
            diagnoses.append(dict(support=op.n,global_fallback=True))
            continue
        omega=op.n/(op.n+128) if i else 1.
        H=omega*op.ops/op.n+(1-omega)*base.ops/base.n
        q,_=solve(H,tau)
        groups.append(q)
        union=np.column_stack(q)
        state=int(km.cluster_centers_[i-1,0]>.5) if i and kw.get("observable",True) else None
        metrics={}
        if state is not None:
            offset=4*state if kw.get("dynamic",True) else 0
            target=axes[:,offset:offset+rank]
            metrics=dict(projector_distance=float(np.linalg.norm(union@union.T-target@target.T)),
                         captured_fraction=float(np.linalg.norm(union.T@target)**2/rank) if rank else None)
        diagnoses.append(dict(support=op.n,ranks=[t.shape[1] for t in q],**metrics))
    def scores(batch):
        x,s,r,m=batch
        j=route(x)
        mse={}
        for label,ids in [("dynamic",j),("global",j*0),("shuffled",3-j)]:
            delta=np.zeros_like(r)
            for i,q in enumerate(groups):
                keep=ids==i
                for k,u in enumerate(q):
                    delta[keep]+=u@(u.T@m[keep,k])
            mse[label]=float(np.square(r-delta).mean())
        mse["base"]=float(np.square(r).mean())
        return mse
    sel=scores(draw(512,train_p))
    test=scores(draw(1024,test_p))
    return dict(rank=rank,settings=dict(kw,train_p=train_p,test_p=test_p,geom_n=samples_per),
                geometry=diagnoses,selection=sel,test=test,gated_test=test["dynamic"] if sel["dynamic"]<sel["base"] else test["base"])


if __name__=="__main__":
    cases=[scenario(r) for r in [0,1,2,4]]
    for params in [dict(observable=False),dict(dynamic=False),dict(signal=.15),
                   dict(complement=False),dict(noise=5.),dict(dynamic=False,noise_shift=True),
                   dict(train_p=.03,test_p=.8,geom_n=256)]:
        cases.append(scenario(4,**params))
    write(Path("reports/synthetic.json"),cases)
