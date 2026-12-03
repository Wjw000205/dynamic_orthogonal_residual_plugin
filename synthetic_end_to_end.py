"""Fit the actual neural proposals and router on independent controlled windows."""
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import TensorDataset
from threadpoolctl import threadpool_limits
from experiment import DEVICE,fit,batches,calibrate
from geometry import descriptors
from plugin import Plugin,context
from native import write


def run(rank):
    rng=np.random.default_rng(2027)
    torch.manual_seed(2027)
    h,l=16,96
    # Each state has four orthogonal smooth curves, with disjoint frequency sets.
    t=np.arange(h)+.5
    axes=np.sqrt(2/h)*np.cos(t[:,None]*np.arange(1,9)*np.pi/h)
    def draw(n):
        j=rng.integers(0,2,n)
        z=rng.normal(size=(n,4))
        x=rng.normal(0,.08,(n,l,4))
        x[:,-4:,0]+=z[:,0,None]
        x[:,:32,0]+=z[:,1,None]
        x[:,:,1]+=z[:,2,None]
        x[:,:,2]+=z[:,3,None]
        b=np.tile((2*j-1)[:,None,None],(1,h,1))
        truth=np.zeros((n,h))
        for k in range(rank):
            truth+=axes[:,4*j+k].T*z[:,k,None]
        y=b+(truth+rng.normal(0,.15,size=(n,h)))[:,:,None]
        ds=TensorDataset(*(torch.from_numpy(v).float() for v in (x,b,y)),torch.arange(n))
        return ds,j
    fit_ds,_=draw(1536)
    gd,_=draw(768)
    select,_=draw(512)
    test,states=draw(768)
    p=Plugin(h,[0]).to(DEVICE)
    trace=fit(p.experts,fit_ds,select,p.indices,2027)
    p.eval()
    with torch.no_grad():
        p.fit_router(torch.cat([context(x,b,p.indices) for x,b,_,_ in batches(fit_ds)]))
        banks,_,diag=calibrate(p,gd,rng)
        def score(ds):
            sums=np.zeros(4)
            routing=[]
            for x,b,y,_ in batches(ds):
                out=p(x,b)
                j=out["state_id"]
                m=out["candidate_predictions"]
                v=[b]
                for key in ["dynamic_orth","global_orth","shuffled_context"]:
                    q=banks[key][j]
                    v.append(b+(q@(q.transpose(-1,-2)@m)).sum(1))
                sums+=[(z-y).square().mean().item()*len(x) for z in v]
                routing.extend(j.tolist())
            return dict(zip(["base","dynamic","global","shuffled"],sums/len(ds))),np.array(routing)
        ss,_=score(select)
        test_scores,route=score(test)
        captures=[]
        for j in np.unique(route):
            q=p.q[j].cpu().numpy()
            union=np.column_stack([u[:,u.any(0)] for u in q])
            for state in range(2):
                n=int(((route==j)&(states==state)).sum())
                true=axes[:,state*4:state*4+rank]
                if n:
                    captures.append(dict(routed=int(j),true_state=state,count=n,rank=union.shape[1],
                        distance=float(np.linalg.norm(union@union.T-true@true.T)),
                        fraction=float(np.square(union.T@true).sum()/rank) if rank else None))
        return dict(rank=rank,seed=2027,fit_windows=len(fit_ds),geometry_windows=len(gd),select_windows=len(select),
                    test_windows=len(test),selection_trace=trace,selection=ss,test=test_scores,
                    gate=bool(ss["dynamic"]<ss["base"]),alignment=captures)
if __name__=="__main__":
    torch.set_num_threads(2)
    with threadpool_limits(limits=2):
        write(Path("reports/synthetic_end_to_end.json"),[run(r) for r in (0,1,2,4)])
