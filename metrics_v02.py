"""All controls use identical origin-aligned cached proposals; score one minibatch at a time."""
import numpy as np
from geometry import Moments


def methods(banks,ridge):
    out={k:v.detach().cpu().numpy() for k,v in banks.items()}
    weights=ridge.detach().cpu().numpy()
    out.update(frozen_base=None,ridge=weights[:1].repeat(len(weights),0),contextual_ridge=weights)
    return out


def components(bank,states,m):
    if bank is None:
        return np.zeros_like(m)
    a=bank[states]
    if bank.ndim==2:
        return m*a[:,:,None,None]
    return a@(a.swapaxes(-1,-2)@m)


def measure(bank,state,data,cfg):
    r,b,m=(data[k] for k in ("r","base","m"))
    n=len(r)
    rows=[]
    branch=[]
    count=0
    max_error=max_delete=0.
    for i in range(0,n,cfg.batch_size):
        sl=slice(i,i+cfg.batch_size)
        v=components(bank,state[sl],m[sl]).astype("float64")
        y=data["target"][sl].astype("float64")
        residual=y-b[sl]
        err=residual-v.sum(1)
        g=(2*residual[:,None]*v-v*v).mean((2,3))
        sq=(err*err).mean((1,2))
        base_sq=(residual*residual).mean((1,2))
        if bank is not None and bank.ndim==4:
            max_error=max(max_error,float(abs(base_sq-sq-g.sum(1)).max()))
            removed=((err[:,None]+v)**2).mean((2,3))-sq[:,None]
            max_delete=max(max_delete,float(abs(removed-g).max()))
        rows.append(np.stack([base_sq,abs(residual).mean((1,2)),sq,abs(err).mean((1,2))],1))
        branch.append(g)
        count+=int((abs(v.sum(1)).max((1,2))>0).sum())
    rows=np.concatenate(rows)
    return dict(rows=rows,gains=np.concatenate(branch),nonzero=count,attribution=max_error,deletion=max_delete)


def candidate_diag(data,cfg):
    m,r=data["m"],data["r"]
    gram=np.zeros((3,3))
    rhs=np.zeros(3)
    sums=np.zeros(3)
    size=r.size
    for pos in range(0,len(r),cfg.batch_size):
        a=np.asarray(m[pos:pos+cfg.batch_size],dtype="float64").transpose(1,0,2,3).reshape(3,-1)
        gram+=a@a.T/size
        rhs+=a@r[pos:pos+cfg.batch_size].ravel().astype("float64")/size
        sums+=a.sum(1)/size
    cov=gram-np.outer(sums,sums)
    std=np.maximum(np.diag(cov),0)**.5
    corr=cov/np.maximum(np.outer(std,std),1e-20)
    eig=np.linalg.eigvalsh(gram).clip(0,None)
    prob=eig/(eig.sum()+1e-30)
    return dict(energy=np.diag(gram).tolist(),raw_gain=(2*rhs-np.diag(gram)).tolist(),correlation=corr.tolist(),
                gram=gram.tolist(),eigenvalues=eig.tolist(),entropy_effective_rank=float(np.exp(-sum(p*np.log(p) for p in prob if p>0))) if eig.sum() else 0.)
