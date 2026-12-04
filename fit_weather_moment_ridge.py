"""Retrospective matched ridge controls for low-band granularity and high-band addition."""
import numpy as np
import pandas as pd
import torch

from adaptive_data import OUT
from native import sha,write
from oci_study import DEVICE,read
from probe_weather_bands import LAM,data
from replay_adaptive import Archive
from summarize_adaptive import paired_intervals,seed_effects
from weather_moment_ridge import frame,predict
from orthogonal_bands import cosine_basis

DEST = OUT/"frequency"
# Same training representation in every arm. Only the tied selection decisions differ.
BLOCKS = {"low_joint":[(0,4)],"low_split":[(j,j+1) for j in range(4)],
          "split_plus_high":[(j,j+1) for j in range(7)]}


def fit(t,fold,dct_control=False):
    groups = frame(DEVICE)
    if dct_control:
        d = cosine_basis(96,device=DEVICE)
        groups = dict(zip(("dc","first","second","rest","high8_15","high16_31","high32_95"),
                          d.split((1,1,1,5,8,16,64),dim=1)))
    u = torch.cat(list(groups.values()),1)
    edges = np.cumsum([0]+[q.size(1) for q in groups.values()]).tolist()
    x,y,_ = data(t,t.indices(fold,"fit"),u)
    z,v,_ = data(t,t.indices(fold,"select"),u)
    center = x.mean(1,keepdim=True)
    scale = x.std(1,correction=0,keepdim=True)
    scale = torch.where(scale>1e-8,scale,1.)
    x,z = (x-center)/scale,(z-center)/scale
    bias = y.mean(1,keepdim=True)
    gram = x.mT@x/len(x[0])
    rhs = x.mT@(y-bias)/len(x[0])
    eye = torch.eye(gram.size(-1),device=DEVICE,dtype=x.dtype)
    weights = torch.stack([torch.linalg.solve(gram+lam*eye,rhs) for lam in LAM],1)
    pred = torch.stack([z@w+bias for w in weights.unbind(1)],1)
    gains = ((2*v[:,None]-pred)*pred).mean(2)/96
    labels = list(t.bank.meta["targets"])
    models,rows = {},[]
    designs = dict(BLOCKS,gate_only=BLOCKS["low_split"],lambda_only=BLOCKS["low_split"])
    if dct_control:
        designs = {"dct_four":BLOCKS["low_split"],"dct_joint":BLOCKS["low_joint"]}
    joint_best,joint_idx = gains[:,:,:8].sum(2).max(1)
    for arm,blocks in designs.items():
        w,intercept = torch.zeros_like(rhs),torch.zeros_like(bias)
        enabled = {}
        for j,k in blocks:
            a,b = edges[j],edges[k]
            best,idx = gains[:,:,a:b].sum(2).max(1)
            on = best>0
            if arm=="gate_only":
                idx = joint_idx
                best = gains[torch.arange(len(labels),device=DEVICE),idx,a:b].sum(1)
                on = best>0
            elif arm=="lambda_only":
                on = joint_best>0
            w[:,:,a:b] = weights[torch.arange(len(labels),device=DEVICE),idx,:,a:b]*on[:,None,None]
            intercept[:,:,a:b] = bias[:,:,a:b]*on[:,None,None]
            for name in list(groups)[j:k]:
                enabled[name] = on
            for c,label in enumerate(labels):
                rows.append(dict(fold=fold,arm=arm,channel=label,group="+".join(list(groups)[j:k]),
                                 enabled=bool(on[c]),ridge=LAM[int(idx[c])],select_gain=float(best[c])))
        models[arm] = dict(version="weather-moment-ridge-1",channels=labels,basis=groups,center=center,
                           scale=scale,weights=w,bias=intercept,enabled=enabled)
    return models,rows


@torch.inference_mode()
def main():
    t = Archive()
    DEST.mkdir(exist_ok=True,parents=True)
    results,choices,contrib,files,targets = [],[],[],{},[]
    max_error = 0.
    for path in sorted(OUT.glob("2021-*/windows.json")):
        fold = path.parent.name
        if sha(path)!=read(path.parent/"2027"/"union.json")["inputs"]["windows"]:
            raise ValueError("Window mismatch")
        models,rows = fit(t,fold)
        choices.extend(rows)
        controls,rows = fit(t,fold,True)
        models.update(controls)
        choices.extend(rows)
        checkpoint = DEST/("ridge_"+fold+".pt")
        torch.save(models["split_plus_high"],checkpoint)
        files[checkpoint.name] = sha(checkpoint)
        models["split_plus_high"] = torch.load(checkpoint,map_location=DEVICE,weights_only=True)
        ids = t.indices(fold,"evaluation")
        gains = {}
        for i in range(0,len(ids),48):
            ix = ids[i:i+48]
            x,b,y,_ = t.batch(ix)
            labels = t.bank.meta["targets"]
            forecasts = {"base":b.double()}
            for arm,m in models.items():
                out = predict(m,x,b,labels,labels,True)
                forecasts[arm] = out["prediction"]
                if arm=="split_plus_high":
                    total = 0.
                    for name,delta in out["components"].items():
                        g = ((2*(y.double()-b)-delta)*delta).mean((1,2))
                        gains[name] = gains.get(name,0.)+float(g.sum())
                        total = total+g
                    direct = ((y.double()-b).square()-(y.double()-out["prediction"]).square()).mean((1,2))
                    max_error = max(max_error,float((total-direct).abs().max()))
            for arm,p in forecasts.items():
                e = y.double()-p
                if arm=="low_split":
                    torch.testing.assert_close(p,predict(models["split_plus_high"],x,b,labels,labels,
                                                         include_high=False),atol=1e-10,rtol=0)
                    torch.testing.assert_close(forecasts["low_joint"],forecasts["dct_joint"],atol=1e-10,rtol=0)
                targets.extend(dict(fold=fold,arm=arm,channel=c,n=len(ix),total=mse)
                               for c,mse in zip(labels,e.square().mean(1).sum(0).tolist()))
                results.append(pd.DataFrame(dict(fold=fold,origin=t.ticks[ix],arm=arm,
                         mse=e.square().mean((1,2)).cpu().numpy(),mae=e.abs().mean((1,2)).cpu().numpy())))
        contrib.extend(dict(fold=fold,group=k,n=len(ids),gain=v/len(ids)) for k,v in gains.items())
    if max_error>1e-9:
        raise ArithmeticError("Nonadditive component gains")
    df = pd.concat(results,ignore_index=True)
    def agg(keys):
        return df.groupby(keys+["arm"],as_index=False).agg(n_origins=("origin","size"),mse=("mse","mean"),mae=("mae","mean"))
    monthly,summary = agg(["fold"]),agg([])
    pairs = [(a,b,l) for a,b in [("low_split","low_joint"),("low_split","dct_four"),
                                  ("gate_only","low_joint"),("lambda_only","low_joint"),
                                  ("low_split","gate_only"),("low_split","lambda_only"),
                                  ("split_plus_high","low_split"),
                                  ("split_plus_high","base")] for l in ("mse","mae")]
    effects = seed_effects(monthly.assign(seed=0),summary.assign(seed=0),pairs)
    ci,_ = paired_intervals(df,pairs,effects)
    target = pd.DataFrame(targets).groupby(["fold","arm","channel"],as_index=False)[["n","total"]].sum()
    target["mse"] = target.total/target.n
    target.to_csv(DEST/"ridge_targets.csv",index=False)
    ci = ci.drop(columns="primary").rename(columns={"positive_fold_seeds":"positive_months","n_fold_seeds":"months"})
    for key,v in [("monthly",monthly),("summary",summary),("paired",ci),("choices",pd.DataFrame(choices)),
                  ("components",pd.DataFrame(contrib))]:
        v.to_csv(DEST/("ridge_"+key+".csv"),index=False)
    df.to_csv(DEST/"ridge_origins.csv.gz",index=False,compression=dict(method="gzip",mtime=0))
    write(DEST/"ridge_check.json",dict(files=files,lambdas=LAM,deterministic=True,max_gain_error=max_error,
          timeline=sha(OUT/"timeline.json"),code={f:sha(f) for f in
          ("fit_weather_moment_ridge.py","weather_moment_ridge.py","orthogonal_bands.py","probe_weather_bands.py")}))
    print(summary)
    print(ci[ci.fold=="all"].to_string(index=False))


if __name__=="__main__":
    main()
