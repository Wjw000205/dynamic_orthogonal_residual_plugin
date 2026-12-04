"""Evaluate only locked artifacts. Emit per-origin risks and paired intervals."""
import math
import time

import numpy as np
import pandas as pd
import torch

from evaluate_v04 import digest
from native import sha,write
from native_oci_v2 import archive,windows,model_path
from oci_runtime import Bank,Model
from oci_study import read,sync
from plugin import Plugin
from study_oci_v2 import OUT,PLAN,DEVICE,REFINE,synth,select_rows,param_count


def verify(name):
    rec = read(OUT/(name+"_lock.json"))
    assert rec["protocol"]==sha(OUT/"protocol.json")
    for k,v in rec["models"].items():
        assert sha(k)==v,k


@torch.inference_mode()
def evaluate(case,seed,arm,model,data,bank,origin,mu=None):
    batch = 64 if mu is not None else 16
    native = isinstance(model,Plugin)
    def predict(x,b):
        if model is None:
            return b
        if native:
            return model(x,b,return_aux=False)
        return model(x,b,bank(x,b))
    xb,bb = data[0][:batch],data[1][:batch]
    for _ in range(3):
        predict(xb,bb)
    start_mem = torch.cuda.memory_allocated() if DEVICE.type=="cuda" else 0
    if DEVICE.type=="cuda":
        torch.cuda.reset_peak_memory_stats()
    timing=[]
    for _ in range(9):
        start = sync()
        predict(xb,bb)
        timing.append(1000*(sync()-start))
    peak = torch.cuda.max_memory_allocated()-start_mem if DEVICE.type=="cuda" else None
    frames,component_rows = [],[]
    for ix in torch.arange(len(data[0]),device=DEVICE).split(batch):
        x,b,y,g = select_rows(data,ix)
        u = g.columns().double()
        e = y.double()-b.double()
        def mse(v):
            return v.square().mean((1,2))
        den = b.shape[1]*b.shape[2]
        coef = lambda v:v.square().sum((1,2))/den
        aux = None
        if model is None:
            p = b
        elif native:
            old = model(x,b)
            p = old["prediction"]
            assert torch.equal(old["state_id"],g.state)
        else:
            aux = model(x,b,g,"aux")
            p = aux["prediction"]
        a = aux["final_coefficients"].double() if aux else u.mT@(p.double()-b.double())
        raw = aux["raw_final_coefficients"].double() if aux else a
        q = u[:,None]*g.masks()[:,:,None]
        parts = q@a[:,None]
        gain = (2*e[:,None]*parts-parts.square()).mean((2,3))
        risk = mse(p.double()-y.double())
        target = u.mT@e
        outside = mse(e-u@target)
        torch.testing.assert_close(risk,outside+coef(a-target),rtol=5e-5,atol=3e-5)
        torch.testing.assert_close(mse(e)-risk,gain.sum(1),rtol=1e-4,atol=3e-5)
        cols = dict(mse=risk,mae=(p.double()-y.double()).abs().mean((1,2)),base_mse=mse(e),
                    raw_mse=mse(u@raw-e),obs_coef=coef(a-target),outside=outside,state=g.state)
        if mu is not None:
            truth = mu[ix].double()
            target = u.mT@truth
            cols.update(signal=coef(a-target),omission=mse(truth-u@target))
        if aux:
            anchor = aux["raw_base_coefficients"].double()
            err = (a-target)
            norm = anchor.norm(dim=1,keepdim=True)
            unit = anchor/norm.clamp_min(model.spec.tau)
            r = (err*unit).sum(1,keepdim=True)
            active = norm>model.spec.tau
            cols.update(radial=coef(r*active),tangent=coef((err-unit*r)*active),near=coef(err*(~active)),
                        near_fraction=(~active).double().mean((1,2)))
        df = pd.DataFrame({k:v.cpu().numpy() for k,v in cols.items()}).assign(origin=origin[ix].cpu().numpy())
        frames.append(df)
        for j in range(g.slots):
            component_rows.append(dict(slot=j,n=len(ix),energy=parts[:,j].square().mean((1,2)).sum().item(),
                                       gain=gain[:,j].sum().item(),negative=(gain[:,j]<0).sum().item()))
    c = pd.DataFrame(component_rows)
    if len(c):
        c=c.groupby("slot").sum()
        c=c.drop(columns="n").div(c.n,axis=0).reset_index().assign(case=case,seed=seed,arm=arm)
    cost = dict(case=case,seed=seed,arm=arm,batch=batch,median_ms=float(np.median(timing)),peak_extra_bytes=peak,
                model_parameters=param_count(model) if model is not None else 0,
                model_bytes=sum(v.numel()*v.element_size() for v in model.state_dict().values()) if model is not None else 0)
    return pd.concat(frames).assign(case=case,seed=seed,arm=arm),c,cost


def intervals(df,native):
    rows=[]
    for case,sub in df.groupby("case"):
        metric = "mse" if native else "signal"
        wide = sub.pivot(index=["origin","seed"],columns="arm",values=metric)
        comparisons = ([(a,b) for a in ("base","legacy_dynamic_orth","role_frozen_mlp") for b in
                        ("role_frozen_mlp","role_full","cross_refine") if a!=b] if native else
                       [(a,"cross_refine") for a in ("base_only","continue_base","direct_refine","self_refine")])
        for left,right in comparisons:
            d = (wide[left]-wide[right]).groupby("origin").mean().to_numpy()
            if native:
                rng = np.random.default_rng(90817)
                blocks = np.lib.stride_tricks.sliding_window_view(d,96)
                means = [blocks[rng.integers(len(blocks),size=math.ceil(len(d)/96))].ravel()[:len(d)].mean()
                         for _ in range(2000)]
                lower,upper=np.quantile(means,[.025,.975])
            else:
                se = d.std(ddof=1)/np.sqrt(len(d))
                lower,upper = d.mean()-1.96*se,d.mean()+1.96*se
            rows.append(dict(case=case,metric=metric,left=left,right=right,improvement=d.mean(),lower=lower,upper=upper,n=len(d)))
    return pd.DataFrame(rows)


def main(domain):
    verify(domain)
    real = domain=="native"
    frames,components,costs,identity=[],[],[],[]
    cases = PLAN[domain]["cases" if real else "tasks"]
    for case in cases:
        for seed in PLAN[domain]["seeds"]:
            bpath = OUT/"banks"/(case+".pt" if real else f"core-{seed}.pt")
            bank = Bank.load(bpath).to(DEVICE)
            folder = OUT/case/str(seed)
            mu=None
            if real:
                cache,meta,_,legacy = archive(case)
                data,origin = windows(cache,meta,"test",None,bank)
                models = {"base":None,"legacy_dynamic_orth":legacy}
                arms = PLAN[domain]["arms"][2:]
            else:
                sample = synth(case,PLAN[domain]["confirmation_seed"],("test",),bank)
                data,origin = sample["test"]
                mu = sample["mu"]
                models={}
                if case=="core":
                    for name in ("cap1","v05"):
                        row = next(r for r in read("reports_independence/admitted.json") if r["seed"]==seed and r["arm"]==name)
                        assert sha(row["path"])==row["sha"]
                        models[name]=Plugin.load(row["path"]).to(DEVICE).eval()
                arms = ("base_only",)+REFINE
            identity.append(dict(case=case,seed=seed,origins=digest(origin),sample=digest(*data[:3]),signal=digest(mu) if mu is not None else None))
            for arm in arms:
                model=Model.load(model_path(case,seed,arm) if real else folder/(arm+".pt")).to(DEVICE)
                assert model.spec.bank_sha==sha(bpath)
                models[arm]=model
            for arm,model in models.items():
                f,c,ct = evaluate(case,seed,arm,model,data,bank,origin,mu)
                if real and arm=="legacy_dynamic_orth":
                    ref=next(r for r in read(cache.parent/"seed_2027/results.json") if r["plugin_variant"]=="dynamic_orth" and r["raw_or_gated"]=="gated")
                    np.testing.assert_allclose([f.mse.mean(),f.mae.mean()],[ref["plugin_mse"],ref["plugin_mae"]],atol=3e-6,rtol=1e-5)
                frames.append(f)
                components.append(c)
                costs.append(ct)
            print(case,seed,len(origin),flush=True)
    root=OUT/domain
    root.mkdir(exist_ok=True)
    df=pd.concat(frames,ignore_index=True)
    assert not df.duplicated(["case","seed","arm","origin"]).any()
    df.to_csv(root/"origins.csv.gz",index=False)
    metrics=[k for k in ("signal","mse","mae","raw_mse","obs_coef","outside","omission","radial","tangent","near","near_fraction") if k in df]
    df.groupby(["case","seed","arm"])[metrics].mean().to_csv(root/"by_seed.csv")
    df.groupby(["case","arm"])[metrics].mean().to_csv(root/"summary.csv")
    intervals(df,real).to_csv(root/"paired.csv",index=False)
    pd.concat(components).to_csv(root/"components.csv",index=False)
    pd.DataFrame(costs).to_csv(root/"costs.csv",index=False)
    metric="mse" if real else "signal"
    tails=[]
    for (case,arm),group in df.groupby(["case","arm"]):
        series=group.groupby("origin")[metric].mean()
        tails.append(dict(case=case,arm=arm,metric=metric,top1pct_share=series.nlargest(math.ceil(len(series)*.01)).sum()/series.sum()))
    pd.DataFrame(tails).to_csv(root/"tails.csv",index=False)
    write(root/"receipt.json",dict(lock=sha(OUT/(domain+"_lock.json")),score_code=sha(__file__),
          origin_sha=sha(root/"origins.csv.gz"),identities=identity))


if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument("domain",choices=["native","synthetic"])
    main(p.parse_args().domain)
