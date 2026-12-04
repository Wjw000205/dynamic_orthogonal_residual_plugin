"""Separate historical group choice, hindsight boundaries, and hindsight readout choice.

The candidate set is all contiguous partitions of DCT indices 0..7, with one
of four already fitted ridge maps (or no update) per block, month and target.
"""
from itertools import combinations

import numpy as np
import pandas as pd
import torch

from adaptive_data import OUT
from native import sha,write
from oci_study import DEVICE,read
from orthogonal_bands import cosine_basis
from probe_weather_bands import LAM,batches,data
from replay_adaptive import Archive
from summarize_adaptive import paired_intervals,seed_effects

DEST = OUT/"ceiling"
R = 8
PARTS = [(0,*cuts,R) for k in range(R) for cuts in combinations(range(1,R),k)]
ACTIONS = ["off"]+[str(x) for x in LAM]


def estimates(t,fold,u):
    x,y,_ = data(t,t.indices(fold,"fit"),u)
    center = x.mean(1,keepdim=True)
    std = x.std(1,correction=0,keepdim=True)
    scale = torch.where(std>1e-8,std,1.)
    x = (x-center)/scale
    bias = y.mean(1,keepdim=True)
    gram = x.mT@x/x.shape[1]
    rhs = x.mT@(y-bias)/x.shape[1]
    eye = torch.eye(gram.size(-1),dtype=x.dtype,device=x.device)
    return center,scale,bias,[torch.linalg.solve(gram+lam*eye,rhs) for lam in LAM]


def panel(t,ids,u,model):
    center,scale,bias,weights = model
    gains,base = [],[]
    for x,y,error in batches(t,ids,u):
        z = (x-center)/scale
        p = torch.stack([torch.zeros_like(y)]+[z@w+bias for w in weights],-1)
        score = ((2*y[...,None]-p)*p)/96
        before = error.square().mean(2)
        for j in range(p.size(-1)):
            after = (error-p[...,j]@u.T).square().mean(2)
            torch.testing.assert_close(before-after,score[...,j].sum(2),atol=1e-8,rtol=0)
        gains.append(score.transpose(0,1).cpu().numpy())
        base.append(before.T.cpu().numpy())
    return np.concatenate(gains),np.concatenate(base)


def optimize(values):
    """Optimal actions for each partition using only this [channel,mode,action] table."""
    choices = np.empty((len(PARTS),len(values),R),int)
    for i,edges in enumerate(PARTS):
        for a,b in zip(edges,edges[1:]):
            choices[i,:,a:b] = values[:,a:b].sum(1).argmax(1)[:,None]
    return choices


def totals(values,choices):
    return np.take_along_axis(values[None],choices[...,None],axis=-1)[...,0].sum(-1)


def best(scores,k=None):
    eligible = np.array([k is None or len(edges)==k+1 for edges in PARTS])
    top = scores[eligible].max(0)
    # Tie rule: least K, then lexicographic cuts. Ignore only summation roundoff.
    return ((scores>=top-1e-14)&eligible[:,None]).argmax(0)


def historical(select,gate):
    fixed = lambda edges: np.full(len(select),PARTS.index(edges))
    plans = optimize(select)
    out = {"joint":fixed((0,8)),"fixed4":fixed((0,1,2,3,8)),"each":fixed(tuple(range(9)))}
    for label,values in [("select",select),("later_week",gate)]:
        scores = totals(values,plans)
        out[label+"_k4"] = best(scores,4)
        out[label+"_any"] = best(scores)
    return plans,out


def hindsight(evaluation,plans,ordinary):
    scores = totals(evaluation,plans)
    chosen = {"oracle_cuts_k4":best(scores,4),"oracle_cuts_any":best(scores)}
    future = optimize(evaluation)
    both = totals(evaluation,future)
    free = {"oracle_joint":ordinary["joint"],"oracle_fixed4":ordinary["fixed4"],
            "oracle_both_k4":best(both,4),"oracle_each":ordinary["each"]}
    np.testing.assert_allclose(both.max(0),both[-1],atol=1e-12)
    return [(k,v,plans) for k,v in chosen.items()]+[(k,v,future) for k,v in free.items()]


@torch.inference_mode()
def main():
    DEST.mkdir(exist_ok=True,parents=True)
    t = Archive()
    labels = np.asarray(t.bank.meta["targets"])
    u = cosine_basis(96,device=DEVICE)[:,:R]
    rows,curves,decisions = [],[],[]
    for path in sorted(OUT.glob("2021-*/windows.json")):
        fold = path.parent.name
        if sha(path)!=read(path.parent/"2027"/"union.json")["inputs"]["windows"]:
            raise ValueError("Changed windows")
        fit = estimates(t,fold,u)
        sel,gate = [panel(t,t.indices(fold,part),u,fit)[0].mean(0) for part in ("select","gate")]
        plans,ordinary = historical(sel,gate)
        ids = t.indices(fold,"evaluation")
        gains,base = panel(t,ids,u,fit)
        options = [(k,v,plans) for k,v in ordinary.items()]+hindsight(gains.mean(0),plans,ordinary)
        channels = np.arange(len(labels))
        for name,partition,bank in options:
            choice = bank[partition,channels]
            by_channel = np.take_along_axis(gains,choice[None,...,None],axis=-1)[...,0].sum(-1)
            mse = base-by_channel
            for c,label in enumerate(labels):
                cuts = PARTS[partition[c]]
                decisions.append(dict(fold=fold,arm=name,channel=label,n=len(ids),K=len(cuts)-1,
                    edges="|".join(map(str,cuts)),actions="|".join(ACTIONS[choice[c,j]] for j in cuts[:-1]),
                    mse=mse[:,c].mean(),gain=by_channel[:,c].mean()))
            curves.append(pd.DataFrame(dict(fold=fold,origin=t.ticks[ids],arm=name,mse=mse.mean(1))))
            for scope,mask in [("all",np.ones(len(labels),bool)),("no_rain",labels!="rain (mm)"),
                               ("no_precip",~np.isin(labels,["rain (mm)","raining (s)"]))]:
                rows.append(dict(fold=fold,scope=scope,arm=name,n=len(ids),mse=mse[:,mask].mean(),
                                 base=base[:,mask].mean(),K=np.mean([len(PARTS[j])-1 for j in partition[mask]])))
        print(fold,flush=True)
    df = pd.concat(curves,ignore_index=True)
    historical_ref = pd.read_csv(OUT/"frequency"/"ridge_origins.csv.gz")
    for arm,ref in [("joint","low_joint"),("fixed4","dct_four")]:
        def aligned(data,key):
            return data[data.arm==key].set_index(["fold","origin"]).mse.sort_index()
        np.testing.assert_allclose(aligned(df,arm),aligned(historical_ref,ref),atol=1e-8,rtol=0)
    stats = pd.DataFrame(rows)
    stats.to_csv(DEST/"cuts_monthly.csv",index=False)
    sums = stats.assign(**{k:stats[k]*stats.n for k in ["mse","base","K"]}).groupby(["scope","arm"])[["n","mse","base","K"]].sum()
    sums[["mse","base","K"]] = sums[["mse","base","K"]].div(sums.n,axis=0)
    sums.to_csv(DEST/"cuts_summary.csv")
    print(sums.loc["all"])
    pd.DataFrame(decisions).to_csv(DEST/"cuts_choices.csv",index=False)
    df.to_csv(DEST/"cuts_origins.csv.gz",index=False,compression=dict(method="gzip",mtime=0))
    # Only assign paired intervals to rules independent of evaluation labels.
    pairs = [(a,b,"mse") for a,b in [("fixed4","joint"),("each","joint"),("each","fixed4"),
             ("select_k4","fixed4"),("later_week_k4","fixed4"),("later_week_any","each"),
             ("later_week_any","joint"),("select_any","each")]]
    def agg(keys):
        return df.groupby(keys+["arm"],as_index=False).agg(mse=("mse","mean"),n_origins=("origin","size")).assign(seed=0)
    effects = seed_effects(agg(["fold"]),agg([]),pairs)
    # The common helper expects both loss columns. Its grouping only uses mse for these pairs.
    ci,_ = paired_intervals(df.assign(mae=np.nan),pairs,effects)
    ci.drop(columns="primary").rename(columns={"positive_fold_seeds":"positive_months","n_fold_seeds":"months"}).to_csv(
        DEST/"cuts_pairs.csv",index=False)
    write(DEST/"cuts_check.json",dict(code=sha(__file__),timeline=sha(OUT/"timeline.json"),partitions=len(PARTS),
          actions=ACTIONS,identity_atol=1e-8,reference=sha(OUT/"frequency"/"ridge_origins.csv.gz"),
          files={p.name:sha(p) for p in DEST.glob("cuts_*.csv*")}))


if __name__=="__main__":
    main()
