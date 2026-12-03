"""Sample-level paired bootstrap for the independent Gaussian null and matched signal."""
from pathlib import Path
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from settings import legacy_exact
from geometry import Moments,solve
from native import write


def simulate():
    cfg=legacy_exact()
    calibration,selection,test=[np.random.default_rng(s) for s in (11,13,12)]
    bootstrap=np.random.default_rng(17)
    h=16
    candidate=np.full(h,.2/np.sqrt(h))
    rows=[]
    for n in [64,128,256,768]:
        for rep in range(100):
            noise=calibration.normal(0,.15,(n,h))
            sel=selection.normal(0,.15,(512,h))
            tst=test.normal(0,.15,(4096,h))
            # All observations have the same candidate. Bootstrap reweights whole samples.
            w=bootstrap.multinomial(n,np.full(n,1/n),size=cfg.bootstrap)/n
            offset=w@noise-noise.mean(0)
            op_norm=(np.linalg.norm(offset,axis=1)*np.linalg.norm(candidate)+abs(offset@candidate))/h
            eps=float(np.quantile(op_norm,cfg.stability_quantile))
            m=np.zeros((n,3,h,1))
            m[:,0,:,0]=candidate
            for scale in (0.,1.,.55):
                signal=scale>0
                mu=candidate*scale
                r=noise+mu
                moment=Moments(h,cfg=cfg)
                moment.add(r[:,:,None],m)
                ops=moment.ops/n
                tau=cfg.penalty*moment.energy/n
                for rule,threshold in [('legacy',tau),('empirical',tau+eps)]:
                    groups,info=solve(ops,threshold,cfg=cfg)
                    u=groups[0]
                    delta=u@(u.T@candidate)
                    def gain(y):
                        return float(np.mean(2*y*delta-delta**2))
                    discovery=gain(r)
                    selected=gain(sel+mu)
                    raw=gain(tst+mu)
                    trace=float(np.sum(u*(ops[0]@u)))
                    rows.append(dict(n=n,rep=rep,signal=signal,signal_scale=scale,rule=rule,rank=sum(v.shape[1] for v in groups),
                            max_eigenvalue=float(np.linalg.eigvalsh(ops[0])[-1]),tau=tau,epsilon=eps,threshold=threshold,
                            calibration_gain=discovery,selection_gain=selected,gate=selected>0,raw_test_gain=raw,
                            gated_test_gain=raw if selected>0 else 0.,population_gain=gain(mu),
                            operator_error=abs(trace-discovery)))
    dest=Path("reports_v02")
    weak=[r for r in rows if r["signal_scale"]==.55]
    write(dest/"near_boundary_power.json",weak)
    pd.DataFrame(weak).to_csv(dest/"near_boundary_power.csv",index=False)
    rows=[r for r in rows if r["signal_scale"]!=.55]
    frame=pd.DataFrame(rows)
    frame.to_csv(dest/"null_signal_monte_carlo.csv",index=False)
    write(dest/"null_signal_monte_carlo.json",rows)
    assert frame.operator_error.max()<1e-12
    print(frame.groupby(["signal","rule","n"]).agg(nonzero=("rank",lambda x:(x>0).mean()),gate=("gate","mean"),
                                                    population=("population_gain","mean")).to_string())

if __name__=="__main__":
    with threadpool_limits(limits=1):
        simulate()
