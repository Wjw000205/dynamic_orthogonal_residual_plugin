"""Run one native backbone per process to isolate vendor modules and benchmark residency."""
import argparse
import gc
import json
import math
import time
from pathlib import Path
import numpy as np
import pandas as pd
import psutil
import torch
from torch.utils.data import DataLoader

from cache import FrozenNative
from evaluate_v04 import OLD, OUT, SEEDS
from experiment import DEVICE
from native import sha, write
from plugin import Plugin
from settings import fingerprint
from study_v02 import load_data, tensor_hash
from verify_v02 import frozen_native


def sync():
    if DEVICE.type=="cuda":
        torch.cuda.synchronize()


def clean():
    gc.collect()
    if DEVICE.type=="cuda":
        torch.cuda.empty_cache()


def now():
    sync()
    return time.perf_counter_ns()


def allocated():
    return torch.cuda.memory_allocated() if DEVICE.type=="cuda" else None


def reset_peak():
    if DEVICE.type=="cuda":
        torch.cuda.reset_peak_memory_stats()


def peak():
    return torch.cuda.max_memory_allocated() if DEVICE.type=="cuda" else None


def measure(fn):
    for _ in range(4):
        fn()
    sync()
    resident=allocated()
    reset_peak()
    samples=[]
    for _ in range(12):
        start=now()
        fn()
        samples.append((now()-start)/1e6)
    top=peak()
    return dict(ms=float(np.median(samples)),min_ms=min(samples),max_ms=max(samples),samples=samples,
                resident_bytes=resident,peak_bytes=top,increment_bytes=top-resident if top is not None else None)


def prep(p):
    sync()
    start_mem=allocated()
    rss=psutil.Process().memory_info().rss
    reset_peak()
    t=now()
    obj=p.prepare_inference()
    elapsed=(now()-t)/1e6
    top=peak()
    return obj,dict(ms=elapsed,source_resident_bytes=start_mem,after_bytes=allocated(),peak_bytes=top,
                    peak_increment=top-start_mem if top is not None else None,rss_delta=psutil.Process().memory_info().rss-rss)


def parity(p,s,ds,n,reference):
    errs={}
    totals=np.zeros(4)
    seen=[]
    for x,b,y,o in DataLoader(ds,batch_size=n,shuffle=False):
        x,b,y=x.to(DEVICE),b.to(DEVICE),y.to(DEVICE)
        a=p(x,b)
        z=s(x,b)
        assert a.keys()==z.keys()
        for k,v in a.items():
            if torch.is_tensor(v):
                if v.is_floating_point():
                    torch.testing.assert_close(v,z[k],atol=3e-5,rtol=2e-5)
                    errs[k]=max(errs.get(k,0.),float((v-z[k]).abs().max()))
                else:
                    assert torch.equal(v,z[k]),k
            else:
                assert v==z[k],k
        fast=p(x,b,return_aux=False)
        quick=s(x,b,return_aux=False)
        torch.testing.assert_close(quick,fast,atol=3e-5,rtol=2e-5)
        torch.testing.assert_close(quick,z["prediction"],atol=3e-5,rtol=2e-5)
        errs["fast_vs_aux"]=max(errs.get("fast_vs_aux",0.),float((quick-z["prediction"]).abs().max()))
        for i,curve in enumerate((z["raw_prediction"],quick)):
            e=y.double()-curve.double()
            totals[2*i]+=float(e.square().mean((1,2)).sum())
            totals[2*i+1]+=float(e.abs().mean((1,2)).sum())
        v=z["components"].double()
        r=y.double()-b.double()
        gains=(2*r[:,None]*v-v*v).mean((2,3)).sum(1)
        err=(r.square().mean((1,2))-(y.double()-z["prediction"].double()).square().mean((1,2))-gains).abs().max()
        errs["attribution"]=max(errs.get("attribution",0.),float(err))
        seen.extend(o.tolist())
    assert seen==ds.origins.tolist()
    result=totals/len(seen)
    delta=max(abs(result-np.array(reference)))
    assert delta<5e-6 and errs["attribution"]<3e-5,(result,reference,errs)
    return dict(n=len(seen),origin_hash=fingerprint(seen),scores=result.tolist(),reference_max_error=delta,
                max_field_errors=errs,exact_discrete=True,status="OK")


def artifact(model,seed,family,method):
    return OLD/"real"/model/str(seed)/family/(method+".pt")


def component_times(p,x,b):
    # Profile full-view kernels independently; cached inputs are intentionally outside these timers.
    j,_,ood=p.route(x,b)
    j=j.masked_fill(ood|(p.support[j]<p.cfg.min_support),0)
    if p.frame_policy=="global":
        j.zero_()
    q=p.q[j]*p.mask[j][:,:,None,:]
    m=p.experts(x,b,p.indices)
    return {"audit_validation":p.gate,"all_candidates":lambda:p.experts(x,b,p.indices),
            "router":lambda:p.route(x,b),"project_all":lambda:q@(q.transpose(-1,-2)@m)}


@torch.no_grad()
def run(model):
    folder,meta,ds=load_data(model)
    backbone,n,cp,commit,base_id=frozen_native(model,folder,meta)
    base=FrozenNative(backbone,96,meta["target_indices"]).eval()
    x,b,_,_=next(iter(DataLoader(ds["test"],batch_size=n)))
    x,b=x.to(DEVICE),b.to(DEVICE)
    torch.testing.assert_close(base(x),b,atol=3e-5,rtol=2e-5)
    old=pd.read_csv(OLD/"results.csv")
    costs,preps,parities,snapshots=[],[],[],[]
    dest=OUT/"bench"/model
    dest.mkdir(parents=True,exist_ok=True)
    for seed,family,method,fixture in [
        (s,f,m,False) for s in SEEDS for f in (("legacy","fixed_dct") if s==2027 else ("legacy",))
        for m in ("global_single_cross","routed_single_cross")]+([(2027,"legacy","global_single_cross",True)] if model=="DLinear" else []):
        file=artifact(model,seed,family,method)
        def load():
            obj=Plugin.load(file,expected=meta).to(DEVICE)
            if fixture:
                # Explicit implementation fixture with a new zero frame; real legal S_select produces a tie.
                obj.q.zero_()
                obj.mask.zero_()
                obj.mark_ready(fingerprint(["OFF benchmark fixture",sha(file)]))
                y=ds["select"]
                base_losses=np.array([np.square(y[i][2].astype(float)-y.base[i]).mean() for i in range(len(y))])
                assert not obj.select(base_losses,base_losses.copy(),y.origins)
            return obj
        common=dict(model=model,seed=seed,family=family,method=method,fixture=fixture,batch=n,device=str(DEVICE))
        if not file.is_file():
            parities.append(dict(**common,status="BLOCKED_MISSING_ARTIFACT",path=str(file)))
            continue
        p=load()
        snap,_=prep(p)
        common.update(gate=p.gate(),snapshot_id=snap.snapshot_id)
        snapshots.append(dict(**common,path=str(file),file_sha=sha(file),manifest=snap.metadata,
                              checkpoint=meta["checkpoint_hash"],base_commit=commit,base_id=base_id,
                              plugin_state_bytes=sum(v.numel()*v.element_size() for v in p.state_dict().values())))
        if not fixture:
            ref=old.query("model==@model and seed==@seed and family==@family and method==@method").set_index("raw_or_gated")
            expected=[ref.loc[k,v] for k in ("raw","gated") for v in ("mse","mae")]
            parities.append(dict(**common,**parity(p,snap,ds["test"],n,expected)))
        del snap,p
        clean()
        for round_id in range(5):
            rc=dict(**common,round=round_id)
            costs.append(dict(**rc,mode="base",path="base_only",**measure(lambda:base(x))))
            for mode in (("audit","prepared") if round_id%2==0 else ("prepared","audit")):
                obj=load()
                if mode=="prepared":
                    image,info=prep(obj)
                    preps.append(dict(**rc,**info))
                    del obj
                    obj=image
                    del image
                clean()
                for flag,label in ((False,"prediction_only"),(True,"full_aux")):
                    costs.append(dict(**rc,mode=mode,path=label,**measure(lambda:obj(x,base(x),return_aux=flag))))
                if mode=="audit":
                    for label,fn in component_times(obj,x,b).items():
                        costs.append(dict(**rc,mode="component",path=label,**measure(fn)))
                    del fn
                del obj
                clean()
        print(model,seed,family,method,fixture,"done",flush=True)
        write(dest/"costs.json",costs)
        write(dest/"prepare.json",preps)
        write(dest/"parity.json",parities)
        write(dest/"snapshots.json",snapshots)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("model",choices=["DLinear","PatchTST","OLinear"])
    run(ap.parse_args().model)
