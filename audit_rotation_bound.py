"""Numerical primal/dual bounds for monthly low-DCT action assignment.

Every month and target has its own 8D orthonormal frame, fixed across origins.
Evaluation-label optimizers here are post-hoc diagnostics, never deployed policies.
"""
import argparse
from itertools import combinations

import numpy as np
import pandas as pd
import torch

from adaptive_data import OUT
from native import sha,write
from oci_study import read
from probe_weather_bands import H,LAM,batches,data,dct
from replay_adaptive import Archive
from select_adaptive import verify
from summarize_adaptive import paired_intervals,seed_effects


ROOT = OUT/"ceiling"
RANK = 8
SEED = 152203
STARTS = 6
SWEEPS = 60
SCOPES = {"all":[], "no_rain":["rain (mm)"], "no_precip":["rain (mm)","raining (s)"]}


def sym(x):
    return (x+x.swapaxes(-2,-1))*.5


def diagonal(d,q):
    return np.diagonal(q.T@d@q,axis1=-2,axis2=-1)


def score(d,q,actions):
    return float(diagonal(d,q)[actions,np.arange(len(actions))].sum())


def dct_policy(d):
    q = np.eye(d.shape[1])
    return q,diagonal(d,q).argmax(0)


def feasible(d,rng):
    """Pairwise projector updates include rank changes and the original DCT candidate."""
    n = d.shape[1]
    scale = max(float(np.abs(d).max()),1e-30)
    v = d/scale
    best = dct_policy(v)
    value = score(v,*best)
    pairs = list(combinations(range(len(v)),2))
    for start in range(STARTS):
        q = np.eye(n) if start==0 else np.linalg.qr(rng.normal(size=(n,n)))[0]
        actions = diagonal(v,q).argmax(0)
        last = score(v,q,actions)
        for _ in range(SWEEPS):
            for t in rng.permutation(len(pairs)):
                i,j = pairs[t]
                index = np.flatnonzero((actions==i)|(actions==j))
                if len(index)<2:
                    continue
                block = q[:,index]
                gain,basis = np.linalg.eigh(sym(block.T@(v[i]-v[j])@block))
                q[:,index] = block@basis
                actions[index] = np.where(gain>0,i,j)
            actions = diagonal(v,q).argmax(0)
            now = score(v,q,actions)
            if now>value:
                best,value = (q.copy(),actions.copy()),now
            if now-last<1e-11:
                break
            last = now
    q,actions = best
    np.testing.assert_allclose(q.T@q,np.eye(n),atol=2e-12,rtol=0.)
    return q,actions


def envelope(d):
    """Minimize trace(Y) - mu sum logdet(Y-Dj) over an SPD interior.

    Convergence quality affects tightness only. The returned shifted envelope
    is checked directly in original units, independently of Newton stopping.
    """
    n = d.shape[1]
    scale = max(float(np.abs(d).max()),1e-30)
    v = d/scale
    eye = np.eye(n)
    ii,jj = np.triu_indices(n)
    e = np.zeros((len(ii),n,n))
    e[np.arange(len(ii)),ii,jj] = 1.
    e = sym(e)
    y = eye*(1.+np.linalg.eigvalsh(v).max())
    for mu in 10.**np.arange(-1,-9,-1):
        for _ in range(55):
            slack = y-v
            inv = sym(np.linalg.inv(slack))
            grad = eye-mu*inv.sum(0)
            g = e.reshape(len(e),-1)@grad.ravel()
            h = mu*(inv[:,None]@e@inv[:,None]).sum(0).reshape(len(e),-1)@e.reshape(len(e),-1).T
            try:
                step = np.linalg.solve(sym(h),-g)
            except np.linalg.LinAlgError:
                break
            slope = g@step
            if slope>=-1e-13:
                break
            direction = np.tensordot(step,e,axes=1)
            linv = np.linalg.inv(np.linalg.cholesky(slack))
            lowest = np.linalg.eigvalsh(sym(linv@direction@linv.swapaxes(1,2))).min()
            alpha = min(1.,-.98/lowest) if lowest<0 else 1.
            old = np.trace(y)-mu*np.linalg.slogdet(slack)[1].sum()
            for _ in range(30):
                trial = y+alpha*direction
                z = trial-v
                if (np.linalg.eigvalsh(z).min()>0 and
                    np.trace(trial)-mu*np.linalg.slogdet(z)[1].sum()<=old+.01*alpha*slope):
                    y = trial
                    break
                alpha *= .5
            else:
                break
    y = sym(y)*scale
    floor = 1e-10*max(scale,1e-8)
    y += eye*(max(0.,-float(np.linalg.eigvalsh(y-d).min()))+floor)
    if not np.isfinite(y).all() or np.linalg.eigvalsh(y-d).min()<floor*.95:
        raise ArithmeticError("Failed envelope feasibility check")
    return y


def check_cases():
    rng = np.random.default_rng(212)
    for n in (2,8):
        q = np.linalg.qr(rng.normal(size=(n,n)))[0]
        for d in (np.zeros((5,n,n)),np.array([q@np.diag(row)@q.T for row in rng.normal(size=(5,n))]),
                  sym(rng.normal(size=(2,n,n)))):
            y = envelope(d)
            value = score(d,*feasible(d,rng))
            if len(d)==2:
                optimum = np.trace(d[1])+np.maximum(0,np.linalg.eigvalsh(d[0]-d[1])).sum()
                np.testing.assert_allclose(value,optimum,atol=1e-10)
            else:
                optimum = diagonal(d,q).max(0).sum()
            if value>optimum+1e-9 or np.trace(y)<optimum-1e-9 or np.trace(y)>optimum+5e-5:
                raise ArithmeticError("Known optimum outside numerical bounds")


def ridge(t,fold,u):
    x,a,_ = data(t,t.indices(fold,"fit"),u)
    center,scale = x.mean(1,keepdim=True),x.std(1,correction=0,keepdim=True)
    scale = torch.where(scale>1e-8,scale,1.)
    x = (x-center)/scale
    intercept = a.mean(1,keepdim=True)
    gram = x.mT@x/x.size(1)
    rhs = x.mT@(a-intercept)/x.size(1)
    eye = torch.eye(gram.size(-1),dtype=gram.dtype,device=gram.device)
    w = torch.stack([torch.linalg.solve(gram+lam*eye,rhs) for lam in LAM],1)
    return center,scale,intercept,w


def sample(t,fold,part,u,model):
    center,scale,intercept,w = model
    targets,predictions,residuals = [],[],[]
    for x,a,e in batches(t,t.indices(fold,part),u):
        p = ((x-center)/scale)[:,None]@w+intercept[:,None]
        targets.append(a)
        residuals.append(e)
        predictions.append(torch.cat((torch.zeros_like(p[:,:1]),p),1))
    a,p = torch.cat(targets,1),torch.cat(predictions,2)
    d = (a.mT[:,None]@p+p.mT@a[:,None]-p.mT@p)/(H*a.size(1))
    return sym(d.cpu().numpy()),a.cpu().numpy(),p.cpu().numpy(),torch.cat(residuals,1).cpu().numpy()


def correction(p,q,actions):
    # Action projections in the chosen frame, then reconstruct in the original eight coordinates.
    return np.stack([p[j]@q[:,i] for i,j in enumerate(actions)],1)@q.T


def evaluate(t,fold,u,labels):
    model = ridge(t,fold,u)
    ds,_,_,_ = sample(t,fold,"select",u,model)
    rng = np.random.default_rng(SEED)
    chosen = [(dct_policy(d),feasible(d,rng)) for d in ds]
    sy = [envelope(d) for d in ds]
    de,a,p,residual = sample(t,fold,"evaluation",u,model)
    rows,certs,panels = [],[],[]
    basis = u.cpu().numpy()
    losses = {"base":np.stack([(residual**2).mean(2),np.abs(residual).mean(2)],-1)}
    for key in ("dct","rotation"):
        losses[key] = np.zeros_like(losses["base"])
    for c,label in enumerate(labels):
        fixed,rotated = chosen[c]
        hindsight_dct = dct_policy(de[c])
        lower = feasible(de[c],rng)
        # Select-rotation is another admissible candidate. Keep the larger attainable value.
        if score(de[c],*rotated)>score(de[c],*lower):
            lower = rotated
        y = envelope(de[c])
        policies = dict(dct=fixed,rotation=rotated,hindsight_dct=hindsight_dct,lower=lower)
        values = {k:score(de[c],*policy) for k,policy in policies.items()}
        error = 0.
        for key,policy in policies.items():
            err = residual[c]-correction(p[c],*policy)@basis.T
            mse = (err*err).mean(1)
            error = max(error,abs(values[key]-(losses["base"][c,:,0]-mse).mean()))
            if key in losses:
                losses[key][c] = np.stack([mse,np.abs(err).mean(1)],1)
        if error>1e-10:
            raise ArithmeticError("Matrix score differs from direct squared-error gain")
        upper = float(np.trace(y))
        if not upper>=values["lower"]>=values["hindsight_dct"]-1e-12:
            raise ArithmeticError("Invalid bounds")
        rows.append(dict(fold=fold,channel=label,n=a.shape[1],select_dct=score(ds[c],*fixed),
                         select_rotation=score(ds[c],*rotated),select_upper=np.trace(sy[c]),**values,upper=upper,
                         width=upper-values["lower"],rotation_minus_dct=values["rotation"]-values["dct"],
                         lower_minus_hindsight_dct=values["lower"]-values["hindsight_dct"],
                         min_slack=np.linalg.eigvalsh(y-de[c]).min(),direct_error=error))
        rec = dict(fold=fold,channel=label,select_D=ds[c],select_Y=sy[c],evaluation_D=de[c],Y=y)
        for k,(q,action) in policies.items():
            rec[k+"_Q"],rec[k+"_actions"] = q,action
        certs.append(rec)
    ticks = t.ticks[t.indices(fold,"evaluation")]
    for scope,drop in SCOPES.items():
        keep = ~np.isin(labels,drop)
        for arm,v in losses.items():
            mse,mae = v[keep].mean(0).T
            panels.append(pd.DataFrame(dict(fold=fold,scope=scope,arm=arm,origin=ticks,mse=mse,mae=mae)))
    return rows,certs,panels


def aggregate(df):
    out=[]
    for scope,drop in SCOPES.items():
        x = df[~df.channel.isin(drop)]
        for fold,v in list(x.groupby("fold"))+[("all",x)]:
            row = dict(scope=scope,fold=fold,n=int(v.drop_duplicates("fold").n.sum()),channels=v.channel.nunique())
            for k in df.columns[3:-2]:
                row[k] = np.average(v[k],weights=v.n)
            out.append(row)
    return pd.DataFrame(out)


def historical_pairs(panel):
    panel.to_csv(ROOT/"rotation_origins.csv.gz",index=False,compression=dict(method="gzip",mtime=0))
    pairs = [(a,b,m) for a,b in [("rotation","dct"),("rotation","base"),("dct","base")] for m in ("mse","mae")]
    intervals=[]
    for scope,g in panel.groupby("scope"):
        def means(keys):
            return g.groupby(keys,as_index=False)[["mse","mae"]].mean().assign(seed=0,n_origins=0)
        effects = seed_effects(means(["fold","arm"]),means(["arm"]),pairs)
        ci,_ = paired_intervals(g,pairs,effects)
        intervals.append(ci.drop(columns="primary").assign(scope=scope))
    pd.concat(intervals).rename(columns={"positive_fold_seeds":"positive_months","n_fold_seeds":"months"}).to_csv(
        ROOT/"rotation_paired.csv",index=False)


def validate():
    d = np.load(ROOT/"rotation_certificates.npz",allow_pickle=False)
    rows = pd.read_csv(ROOT/"rotation_channels.csv",float_precision="round_trip")
    peak = 0.
    for i,r in rows.iterrows():
        assert d["fold"][i]==r.fold and d["channel"][i]==r.channel
        m,y = d["evaluation_D"][i],d["Y"][i]
        np.testing.assert_allclose(m,sym(m),atol=0,rtol=0)
        np.testing.assert_allclose(y,y.T,atol=0,rtol=0)
        np.testing.assert_allclose(np.trace(y),r.upper,atol=1e-14,rtol=0)
        if np.linalg.eigvalsh(y-m).min()<=0:
            raise ArithmeticError("Nonpositive dual slack")
        if np.linalg.eigvalsh(d["select_Y"][i]-d["select_D"][i]).min()<=0 or r.select_upper<r.select_rotation:
            raise ArithmeticError("Invalid selection-week envelope")
        for k in ("dct","rotation","hindsight_dct","lower"):
            q,action = d[k+"_Q"][i],d[k+"_actions"][i]
            if np.any(action<0) or np.any(action>=len(m)):
                raise ArithmeticError("Invalid action")
            peak = max(peak,float(np.abs(q.T@q-np.eye(RANK)).max()))
            np.testing.assert_allclose(score(m,q,action),r[k],atol=1e-13,rtol=0)
        if not r.upper>=r.lower>=r.hindsight_dct-1e-12:
            raise ArithmeticError("Invalid saved interval")
    if peak>2e-12:
        raise ArithmeticError("Nonorthogonal primal")
    return peak


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true",help="Verify saved certificates without rebuilding the predictions")
    args = parser.parse_args()
    torch.set_num_threads(1)
    check_cases()
    if args.check:
        print("max orthogonality error",validate())
        return
    verify(OUT/"training_lock.json")
    ROOT.mkdir(exist_ok=True,parents=True)
    t = Archive()
    labels = list(t.bank.meta["targets"])
    u = dct()[:,:RANK]
    rows,certs,panels = [],[],[]
    for path in sorted(OUT.glob("2021-*/windows.json")):
        fold = path.parent.name
        if read(path.parent/"2027"/"union.json")["inputs"]["windows"]!=sha(path):
            raise ValueError("Window identity mismatch")
        scores,records,losses = evaluate(t,fold,u,labels)
        rows.extend(scores)
        certs.extend(records)
        panels.extend(losses)
        print(fold,flush=True)
    frame = pd.DataFrame(rows)
    summary = aggregate(frame)
    frame.to_csv(ROOT/"rotation_channels.csv",index=False)
    summary.to_csv(ROOT/"rotation_summary.csv",index=False)
    historical_pairs(pd.concat(panels))
    np.savez_compressed(ROOT/"rotation_certificates.npz",**{k:np.stack([r[k] for r in certs]) for k in certs[0]})
    peak = validate()
    files = ["rotation_channels.csv","rotation_summary.csv","rotation_certificates.npz",
             "rotation_origins.csv.gz","rotation_paired.csv"]
    write(ROOT/"rotation_receipt.json",dict(code=sha(__file__),probe=sha("probe_weather_bands.py"),
          windows={p.parent.name:sha(p) for p in OUT.glob("2021-*/windows.json")},
          timeline=sha(OUT/"timeline.json"),seed=SEED,starts=STARTS,sweeps=SWEEPS,
          actions=[0,*LAM],zero_index=0,torch=str(torch.__version__),numpy=np.__version__,
          orthogonality_error=peak,direct_error=frame.direct_error.max(),min_slack=frame.min_slack.min(),
          files={p:sha(ROOT/p) for p in files}))
    print(summary.to_string(index=False))


if __name__=="__main__":
    main()
