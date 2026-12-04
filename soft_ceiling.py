"""Hindsight bounds for fixed monthly orthogonal assignments with continuous shrinkage.

Use only locked evaluation moments. No optimizer state here is a deployable policy.
The dual certificate covers all scales in [0,1] by the quadratic Bernstein identity.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from audit_rotation_bound import envelope, sym
from gain_ceiling import (HIGH_GROUPS, LOW_GROUPS, fixed_value, read_month,
                          solve_low, tables, verify_low)
from native import sha, write
from oci_study import read


BINS = 64
PAIRS = [(i,j) for i in range(8) for j in range(i+1,8)]


def best_scale(d,v):
    """Elementwise exact max of a*d+a*(1-a)*v for 0<=a<=1, including flat directions."""
    optimum = np.divide(d+v,2*v,out=np.zeros_like(d,dtype=float),where=v>0).clip(0.,1.)
    # Checking endpoints also handles zero power and negative roundoff.
    val = optimum*(d+(1.-optimum)*v)
    alpha = np.where(val>np.maximum(0.,d),optimum,(d>0).astype(float))
    return alpha*(d+(1.-alpha)*v),alpha


def fixed_soft(d,v,edges):
    """One expert and one scale per fixed group."""
    return float(sum(best_scale(d[:,a:b].sum(1),v[:,a:b].sum(1))[0].max()
                     for a,b in zip(edges,edges[1:])))


def optimal_columns(d,v,q):
    diag = np.diagonal(q.T@d@q,axis1=-2,axis2=-1)
    power = np.diagonal(q.T@v@q,axis1=-2,axis2=-1)
    values,scales = best_scale(diag,power)
    ids = values.argmax(0)
    ix = ids,np.arange(q.shape[1])
    return float(values[ix].sum()),ids,scales[ix]


def improve(d,v,start):
    """Jacobi sweeps. Refine angles while reoptimizing both scales and identities exactly."""
    q = start.copy()
    for width in (np.pi/4,np.pi/4,np.pi/4,.08,.08,.012,.002):
        angles = np.linspace(-width,width,17)
        c,s = np.cos(angles),np.sin(angles)
        c2,s2,cs = c*c,s*s,2*c*s
        for i,j in PAIRS:
            plane = q[:,[i,j]]
            def scores(mat):
                b = plane.T@mat@plane
                x,y,t = b[:,0,0,None],b[:,1,1,None],b[:,0,1,None]
                return np.stack((x*c2+y*s2+t*cs,x*s2+y*c2-t*cs))
            value,_ = best_scale(scores(d),scores(v))
            gain = value.max(1).sum(0)
            k = gain.argmax()
            if gain[k]>gain[len(angles)//2]+1e-15:
                q[:,[i,j]] = plane@np.array([[c[k],-s[k]],[s[k],c[k]]])
    return q


def attainable(d,v,hard_q):
    best = None
    for start in (hard_q,np.eye(8)):
        for q in (start,improve(d,v,start)):
            score,j,alpha = optimal_columns(d,v,q)
            if best is None or score>best[0]:
                best = score,q,j,alpha
    return best[1:]


def controls(d,v,bins=BINS):
    """Exact quadratic Bernstein control matrices for each subinterval.

    For midpoint m and half-width h the middle control is F(m)+h^2 V.
    The two other controls are the endpoint matrices. Adjacent intervals
    share endpoints, so storing a single alternating sequence suffices.
    """
    if bins<1:
        raise ValueError("Expected a positive grid size")
    a = np.linspace(0.,1.,2*bins+1)
    curve = a*(1.-a)
    curve[1::2] += .25/(bins*bins)
    return a[:,None,None]*d[:,None]+curve[:,None,None]*v[:,None]


def continuous_envelope(d,v):
    """Use a small active set for speed; verify against every control independently."""
    all_controls = controls(d,v)
    norm = max(np.abs(all_controls).max(),1e-15)
    active = [np.zeros_like(d[0]),*d[1:],*(.5*d+.25*v)[1:]]
    for _ in range(4):
        y = envelope(np.stack(active))
        violations = -np.linalg.eigvalsh(y-all_controls)[...,0]
        if violations.max()<norm*1e-6:
            break
        for row,k in enumerate(violations.argmax(1)):
            if violations[row,k]>norm*1e-6:
                active.append(all_controls[row,k])
    # Any PSD addition preserves already satisfied inequalities. Repair
    # residual violations direction by direction and leave a numerical margin.
    affected = all_controls[violations>0]
    for point in affected:
        eig,q = np.linalg.eigh(point-y)
        y += (q*eig.clip(min=0))@q.T
    slack = np.linalg.eigvalsh(y-all_controls).min()
    return sym(y)+np.eye(d.shape[-1])*(max(0.,-slack)+norm*1e-10)


def verify_soft(d,v,q,actions,alpha,bound):
    """Check a feasible frame, reconstruction of its gain, and continuous dual feasibility."""
    if (q.shape!=(8,8) or bound.shape!=(8,8) or actions.shape!=(8,) or alpha.shape!=(8,)
            or actions.dtype.kind not in "iu" or actions.min()<0 or actions.max()>=len(d)
            or any(not np.isfinite(x).all() for x in (q,bound,alpha))
            or (alpha<0).any() or (alpha>1).any()):
        raise ValueError("Malformed continuous certificate")
    orth = float(np.max(np.abs(q.T@q-np.eye(8))))
    if orth>2e-11 or np.max(np.abs(bound-bound.T))>1e-12:
        raise ArithmeticError("Invalid frame or asymmetric certificate")
    slack = float(np.linalg.eigvalsh(bound-controls(d,v)).min())
    if slack<0:
        raise ArithmeticError("Continuous certificate misses a Bernstein control")
    gain = sum(float(q[:,i]@(a*d[j]+a*(1-a)*v[j])@q[:,i]) for i,(j,a) in enumerate(zip(actions,alpha)))
    diag,power = np.diagonal(d,axis1=-2,axis2=-1),np.diagonal(v,axis1=-2,axis2=-1)
    fixed = fixed_soft(diag,power,LOW_GROUPS)
    each = float(best_scale(diag,power)[0].max(0).sum())
    upper = float(np.trace(bound))
    if min(fixed,each-fixed,gain-each,upper-gain)<-2e-10:
        raise ArithmeticError("Inconsistent fixed, coordinate, feasible and upper gains")
    return dict(lower=gain,upper=upper,fixed=fixed,diagonal=each,min_slack=slack,orth_error=orth)


def read_input(path):
    low,high,base,channels,n = read_month(path)
    with np.load(path,allow_pickle=False) as data:
        v,w = (data[k].astype(float) for k in ("power_low","power_high"))
    if v.shape!=low.shape or w.shape!=high.shape or not np.isfinite(v).all() or not np.isfinite(w).all():
        raise ValueError("Invalid energy matrices")
    np.testing.assert_allclose(v,v.swapaxes(-1,-2),rtol=1e-10,atol=1e-11)
    if np.any(v[:,0]) or np.any(w[:,0]) or w.min()<-1e-10 or np.linalg.eigvalsh(v).min()<-1e-10:
        raise ValueError("Energy not PSD or nonzero disabled expert")
    return low,high,sym(v),w,base,channels,n


def cert_for(d,v):
    q,j,y = solve_low(d,{})
    r,k,a = attainable(d,v,q)
    return dict(hard_q=q,hard_actions=j,hard_bound=y,soft_q=r,soft_actions=k,soft_alpha=a,
                soft_bound=continuous_envelope(d,v))


def make(path,cert):
    low,_,power,_,_,_,_ = read_input(path)
    rows=[cert_for(d,v) for d,v in zip(low,power)]
    np.savez_compressed(cert,input_sha=np.array(sha(path)),bins=BINS,
                        **{key:np.stack([row[key] for row in rows]) for key in rows[0]})


def verify_file(path,cert):
    low,high,v,w,base,labels,n = read_input(path)
    fold,seed = path.parent.name,int(path.stem.split("_")[-1])
    rows=[]
    with np.load(cert,allow_pickle=False) as saved:
        if str(saved["input_sha"])!=sha(path) or int(saved["bins"])!=BINS:
            raise ValueError("Changed evaluation input or certificate grid")
        arrays={k:saved[k] for k in saved.files if k.startswith(("hard_","soft_"))}
    for i,label in enumerate(labels):
        hard=verify_low(low[i],*[arrays["hard_"+k][i] for k in ("q","actions","bound")])
        soft=verify_soft(low[i],v[i],*[arrays["soft_"+k][i] for k in ("q","actions","alpha","bound")])
        for name,result in [("hard",hard),("soft",soft)]:
            if name=="hard":
                fixed_high=fixed_value(high[i],HIGH_GROUPS)
                each_high=high[i].max(0).sum()
            else:
                fixed_high=fixed_soft(high[i],w[i],HIGH_GROUPS)
                each_high=best_scale(high[i],w[i])[0].max(0).sum()
            result["fixed"]+=fixed_high
            for k in ("lower","upper","diagonal"):
                result[k]+=each_high
            rows.append(dict(fold=fold,seed=seed,channel=label,n=n,base=base[i],pool=name,
                             high_fixed=fixed_high,high=each_high,**result))
        if min(soft[k]-hard[k] for k in ("lower","fixed","diagonal"))<-2e-10:
            raise ArithmeticError("Continuous class must contain every binary choice")
    return rows


def process(job):
    path,check = job
    cert=path.with_name("ceiling_"+path.name.removeprefix("evaluation_"))
    with threadpool_limits(limits=1,user_api="blas"):
        if not check:
            make(path,cert)
        rows=verify_file(path,cert)
    return cert,rows


def run(root,check=False,workers=1):
    paths=sorted(root.glob("????-??/evaluation_*.npz"))
    if not paths:
        raise FileNotFoundError("No evaluation matrices found")
    files,expected={},{}
    if (root/"protocol.json").exists():
        plan=read(root/"protocol.json")
        receipt=read(root/"evaluation.json")
        if receipt["policy_lock"]!=sha(root/"policy_lock.json"):
            raise ValueError("Changed policy lock")
        for f in ("protocol.json","evaluation.json","policy_lock.json"):
            files[f]=sha(root/f)
        for fold in plan["months"]:
            window=root/fold/"windows.json"
            files[window.relative_to(root).as_posix()]=sha(window)
            n=len(read(window)["evaluation"])
            if n:
                for seed in plan["seeds"]:
                    expected[root/fold/f"evaluation_{seed}.npz"]=n
        if set(paths)!=set(expected):
            raise ValueError("Unexpected month or seed coverage")
        for path in paths:
            key=(Path("reports_soft")/path.relative_to(root)).as_posix()
            if sha(path)!=receipt["files"].get(key):
                raise ValueError(f"Changed input {key}")
    rows=[]
    jobs=[(path,check) for path in paths]
    def collect(results):
        for cert,month in results:
            path=cert.with_name("evaluation_"+cert.name.removeprefix("ceiling_"))
            if expected and month[0]["n"]!=expected[path]:
                raise ValueError(f"Origin count changed in {path}")
            files[cert.relative_to(root).as_posix()]=sha(cert)
            rows.extend(month)
            print(path.parent.name,path.stem,"verified",flush=True)
    if workers==1:
        collect(map(process,jobs))
    else:
        with ProcessPoolExecutor(max_workers=workers) as executor:
            collect(executor.map(process,jobs))
    frames=tables(rows)
    for key,frame in frames.items():
        path=root/f"ceiling_{key}.csv"
        if check:
            pd.testing.assert_frame_equal(frame,pd.read_csv(path,float_precision="round_trip"),
                                          check_exact=False,atol=1e-13,rtol=1e-12)
        else:
            frame.to_csv(path,index=False)
        files[path.name]=sha(path)
    channels=frames["channels"]
    receipt=dict(code=sha(__file__),dependencies={p:sha(p) for p in ("gain_ceiling.py","audit_rotation_bound.py")},
                 bins=BINS,input_count=len(paths),min_slack=float(channels.min_slack.min()),
                 max_orth_error=float(channels.orth_error.max()),files=files)
    path=root/"ceiling_check.json"
    if check:
        if receipt!=read(path):
            raise ValueError("Certificate receipt mismatch")
    else:
        write(path,receipt)
    print(frames["summary"].to_string(index=False))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=Path("reports_soft"))
    parser.add_argument("--workers",type=int,default=1)
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    run(args.root,args.check,args.workers)
