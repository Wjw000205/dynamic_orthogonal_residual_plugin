"""Formal calibration on the fixed native backbone caches. Test access is a separate command."""
import argparse
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from component_v06 import atomic_save
from evaluate_v04 import digest
from native import sha,write
from oci_net import Geometry
from oci_runtime import Bank,BANK_VERSION,ModelSpec,Model
from plugin import Plugin
from study_oci_v2 import OUT,PLAN,DEVICE,fit,inherit,lock,sources
from oci_study import read


def model_path(case,seed,arm):
    root = OUT/case/str(seed)
    if case=="weather_DLinear_96" and arm!="initial":
        root = root/"recovery"
    return root/(arm+".pt")


def weather_optimizer_settings(optimizer,args,kwargs):
    for group in optimizer.param_groups:
        group["lr"] = .00001
    grads=[p.grad for group in optimizer.param_groups for p in group["params"] if p.grad is not None]
    norm=torch.stack([g.double().norm() for g in grads]).norm()
    if not torch.isfinite(norm):
        raise FloatingPointError("nonfinite Weather gradient before clipping")
    for grad in grads:
        grad.mul_(norm.clamp_min(1).reciprocal().to(grad))


def archive(case):
    root = Path("reports")/case
    cache = root/"cache"
    meta = read(cache/"manifest.json")
    source = root/"seed_2027/plugin.pt"
    parent = Plugin.load(source,expected=meta,legacy_replay=True).to(DEVICE).eval()
    assert sha(meta["checkpoint"])==meta["checkpoint_hash"] and meta["parity_max_abs"]<1e-5
    assert meta["scale"]=="native standardized" and meta["targets"]==[meta["columns"][i] for i in meta["target_indices"]]
    splits = [meta["splits"][s] for s in ("fit","geom","select","test")]
    assert all(a["stop"]<=b["start"] for a,b in zip(splits,splits[1:]))
    return cache,meta,source,parent


def export_bank(case):
    cache,meta,source,parent = archive(case)
    assert sha(meta["data_path"])==meta["data_sha256"]
    raw = pd.read_csv(meta["data_path"])
    assert list(raw.columns[1:])==meta["columns"]
    a = raw[meta["columns"]].to_numpy()
    train = a[:meta["splits"]["fit"]["start"]]
    np.testing.assert_allclose(train.mean(0),meta["scaler_mean"],atol=2e-7,rtol=1e-7)
    np.testing.assert_allclose(train.std(0),meta["scaler_scale"],atol=2e-7,rtol=1e-7)
    assert sha(cache/"series.npy")==meta["files"]["series.npy"]
    np.testing.assert_allclose(np.load(cache/"series.npy"),((a-meta["scaler_mean"])/meta["scaler_scale"]).astype("float32"),atol=1e-5,rtol=1e-6)
    states,k,h,_ = parent.q.shape
    width = int(parent.mask.flatten(1).sum(1).max())
    u = parent.q.new_zeros(states,h,width)
    owner = torch.full((states,width),-1,device=DEVICE,dtype=torch.long)
    for s in range(states):
        columns,slots = [],[]
        for j in range(k):
            q = parent.q[s,j][:,parent.mask[s,j]]
            columns.append(q)
            slots.extend([j]*q.shape[1])
        u[s,:,:len(slots)] = torch.cat(columns,1)
        owner[s,:len(slots)] = torch.tensor(slots,device=DEVICE,dtype=torch.long)
    tensors = {k:getattr(parent,k).cpu() for k in ("mean","std","cutoff","support")}
    tensors.update(union=u.cpu(),owner=owner.cpu(),centers=parent.centers[:int(parent.nproto)].cpu())
    info = {k:meta[k] for k in ("scale","channels","targets","scaler_mean","scaler_scale","checkpoint_hash") if k in meta}
    info.update(channels=meta["columns"],indices=meta["target_indices"],context_window=parent.cfg.context_window,
                min_support=parent.cfg.min_support,source=sha(source),manifest=sha(cache/"manifest.json"))
    info["global"] = parent.frame_policy=="global"
    bpath = OUT/"banks"/(case+".pt")
    if not bpath.exists():
        atomic_save(bpath,dict(version=BANK_VERSION,tensors=tensors,meta=info))
    bank = Bank.load(bpath).to(DEVICE)
    assert bank.meta==info and all(torch.equal(getattr(bank,k).cpu(),v) for k,v in tensors.items())
    return cache,meta,parent,bpath,bank


def windows(cache,meta,split,n,bank):
    for f in (split+".npy",split+"_origins.npy"):
        assert sha(cache/f)==meta["files"][f]
    origins = np.load(cache/(split+"_origins.npy"))
    bounds = meta["splits"][split]
    assert np.array_equal(origins,np.arange(bounds["start"],bounds["start"]+bounds["used"]))
    assert origins[-1]+meta["H"]<=bounds["stop"]
    ids = np.arange(len(origins)) if n is None else np.linspace(0,len(origins)-1,min(n,len(origins)),dtype=int)
    origins = origins[ids]
    series = np.load(cache/"series.npy",mmap_mode="r")
    x = torch.from_numpy(series[origins[:,None]+np.arange(-meta["L"],0)]).to(DEVICE)
    b = torch.from_numpy(np.load(cache/(split+".npy"),mmap_mode="r")[ids]).to(DEVICE)
    y = torch.from_numpy(series[origins[:,None]+np.arange(meta["H"])][:,:,meta["target_indices"]]).to(DEVICE)
    gs = [bank(a,c) for a,c in zip(x.split(64),b.split(64))]
    geo = Geometry(torch.cat([g.basis for g in gs]),torch.cat([g.owner for g in gs]),bank.slots,torch.cat([g.state for g in gs]))
    return (x,b,y,geo),torch.from_numpy(origins).to(DEVICE)


def train_all():
    files = []
    for case in PLAN["native"]["cases"]:
        cache,meta,parent,bpath,bank = export_bank(case)
        data = {k:windows(cache,meta,k,n,bank) for k,n in (("fit",384),("select",256))}
        for split,(d,ids) in data.items():
            x,b,_,g = d
            with torch.no_grad():
                ref = parent(x[:16],b[:16])
                assert torch.equal(ref["state_id"],g.state[:16])
            write(OUT/case/(split+"_origins.json"),ids.tolist())
        for seed in PLAN["native"]["seeds"]:
            folder = OUT/case/str(seed)
            spec = ModelSpec(tuple(meta["columns"]),tuple(meta["targets"]),meta["H"],len(bank.support),sha(bpath),meta["scale"],"initial",hidden=27)
            torch.manual_seed(seed)
            initial = fit(folder/"initial.pt",Model(spec).to(DEVICE),"initial",data,6,16,seed,sources(data,bpath))
            for arm in ("role_frozen_mlp","role_full","cross_refine"):
                src = model_path(case,seed,"role_frozen_mlp" if arm=="cross_refine" else "initial")
                net = inherit(Model.load(src),arm,seed)
                ident = sources(data,bpath,src)
                hook = nullcontext()
                if case=="weather_DLinear_96":
                    from torch.optim.optimizer import register_optimizer_step_pre_hook
                    ident["recovery"] = sha(OUT/"weather_recovery.json")
                    hook = register_optimizer_step_pre_hook(weather_optimizer_settings)
                with hook:
                    fit(model_path(case,seed,arm),net,arm,data,6,16,seed,ident)
            files.extend([model_path(case,seed,a) for a in ("initial","role_frozen_mlp","role_full","cross_refine")]+[bpath])
    lock(OUT/"native_lock.json",files)


if __name__=="__main__":
    train_all()
