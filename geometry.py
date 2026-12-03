"""Float64 streaming moments and approximate joint orthogonal allocation."""
import numpy as np
from scipy.fft import dct


def dictionary(h, full=False):
    if full or h<=192:
        return np.eye(h)
    t = np.arange(h)[:,None]+0.5
    basis = np.cos(np.pi*t*np.arange(64)/h)*np.sqrt(2/h)
    basis[:,0] /= np.sqrt(2)
    return basis


class Moments:
    def __init__(self, h, full=False):
        self.D = dictionary(h,full)
        d = self.D.shape[1]
        self.h, self.n, self.energy, self.outside = h,0,0.,0.
        self.ops = np.zeros((3,d,d))
        self.pca = np.zeros((d,d))
        self.gram = np.zeros((3,3))
        self.rhs = np.zeros(3)

    def add(self, r, m):
        if not len(r):
            return
        r,m = r.astype("float64"),m.astype("float64")
        n,h,c = r.shape
        a = self.D.T @ r
        b = self.D.T @ m
        def flatten(z):
            return z.swapaxes(-1,-2).reshape(-1,z.shape[-2])
        ar = flatten(a)
        self.n += n
        energy = np.square(r).sum()
        self.energy += energy/(h*c)
        self.outside += (energy-np.square(a).sum())/(h*c)
        self.pca += ar.T @ ar/(h*c)
        mf = m.transpose(1,0,2,3).reshape(3,-1)
        self.gram += mf @ mf.T/(h*c)
        self.rhs += mf @ r.ravel()/(h*c)
        for k in range(3):
            bk = flatten(b[:,k])
            cross = ar.T @ bk
            self.ops[k] += (cross+cross.T-bk.T@bk)/(h*c)

    def ridge(self):
        lam = 1e-3*max(np.trace(self.gram)/3,1e-12)
        return np.linalg.solve(self.gram+lam*np.eye(3),self.rhs),lam/max(self.n,1)


def objective(q, ops, labels):
    return float(sum(q[:,i] @ ops[k] @ q[:,i] for i,k in enumerate(labels)))


def solve(ops, tau, budget=8, steps=20):
    k,d,_ = ops.shape
    q = np.empty((d,0))
    labels = []
    tol = 1e-12*max(np.linalg.norm(ops),tau,1e-12)
    for _ in range(min(d,budget)):
        complement = np.linalg.qr(q,mode="complete")[0][:,len(labels):] if labels else np.eye(d)
        maxima = []
        for op in ops:
            eig,vec = np.linalg.eigh(complement.T @ op @ complement)
            maxima.append((eig[-1],complement@vec[:,-1]))
        best = int(np.argmax([v for v,_ in maxima]))
        value,direction = maxima[best]
        if value<=tau+tol:
            break
        q = np.column_stack([q,direction])
        labels.append(best)
    initial = current = objective(q,ops,labels)
    reason = "zero rank" if not labels else "step limit"
    for _ in range(steps if labels else 0):
        g = 2*np.column_stack([ops[k]@q[:,i] for i,k in enumerate(labels)])
        inner = q.T@g
        tangent = g-q@((inner+inner.T)/2)
        rate = 1/max(np.linalg.norm(ops),1e-15)
        for _ in range(25):
            proposal = np.linalg.qr(q+rate*tangent)[0]
            val = objective(proposal,ops,labels)
            if val>current+tol:
                q,current = proposal,val
                break
            rate *= .5
        else:
            reason = "line search converged"
            break
    groups, margins = [],[]
    for branch,op in enumerate(ops):
        u = q[:,np.array(labels,dtype=int)==branch]
        e,v = np.linalg.eigh(u.T@op@u)
        margins.append((e-tau).tolist())
        groups.append(u@v[:,e>tau+tol])
    return groups,dict(greedy=initial,refined=current,stop=reason,margins=margins,
                       eigenvalues=np.linalg.eigvalsh(ops).tolist(),tau=tau,
                       final_penalized=sum(float(np.sum(u*(op@u)))-tau*u.shape[1] for u,op in zip(groups,ops)))


def descriptors(q):
    rank = q.shape[1]
    return dict(rank=rank,coverage=(q*q).sum(1).tolist(),
                bands=[float(np.sum(f*f)/rank) if rank else None for f in np.array_split(dct(q,axis=0,norm="ortho"),3)],
                roughness=float(np.square(np.diff(q,axis=0)).sum()/rank) if rank else None)
