"""Fresh native parity and paired timing; run each backbone in an isolated process."""
import argparse
import importlib
import json
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from torch.utils.data import DataLoader
from cache import FrozenNative
from plugin import Plugin,Direct
from native import RECIPES,sha,write
from study_v02 import load_data,DEST,MODELS,tensor_hash,DEVICE


def frozen_native(model,folder,meta):
    repo=Path("vendor")/model
    commit=subprocess.check_output(["git","-C",repo,"rev-parse","HEAD"],text=True).strip()
    assert commit==meta["backbone_commit"]
    config=folder/"resolved_configs/native.json"
    assert sha(config)==meta["native_config_id"]
    args=SimpleNamespace(**json.loads(config.read_text()))
    if model=="OLinear":
        args.root_path=str((folder/"inputs").resolve())
        for f,d in meta["matrix_hashes"].items():
            assert sha(Path(args.root_path)/f)==d
    sys.path.insert(0,str((repo/RECIPES[model][0]).resolve()))
    module=importlib.import_module(("model." if model=="OLinear" else "models.")+model)
    net=module.Model(args).to(DEVICE)
    ckpt=next((folder/"ckpt").rglob("checkpoint.pth"))
    net.load_state_dict(torch.load(ckpt,map_location=DEVICE,weights_only=True))
    net.eval().requires_grad_(False)
    before=tensor_hash(net)
    n=args.test_batch_size if model=="OLinear" else args.batch_size
    return net,n,ckpt,commit,before


@torch.inference_mode()
def check(model):
    folder,meta,ds=load_data(model)
    net,n,ckpt,commit,before=frozen_native(model,folder,meta)
    x,b,_,_=next(iter(DataLoader(ds["select"],batch_size=n)))
    x,b=x.to(DEVICE),b.to(DEVICE)
    base=FrozenNative(net,meta["H"],meta["target_indices"])
    native=base(x)
    torch.testing.assert_close(native,b,atol=3e-5,rtol=2e-5)
    def bench(fn,warm=4,reps=30):
        for _ in range(warm):
            fn()
        if x.is_cuda:
            torch.cuda.synchronize()
        t=time.perf_counter()
        for _ in range(reps):
            fn()
        if x.is_cuda:
            torch.cuda.synchronize()
        return (time.perf_counter()-t)/reps
    out=[]
    controls=[]
    direct_done=set()
    for path in sorted((DEST/"runs"/model).glob("*/*/*/plugin.pt")):
        p=Plugin.load(path,expected=meta).to(DEVICE)
        wrapper=FrozenNative(net,p.h,p.indices,p)
        wrapper.train()
        assert not net.training and not any(v.grad is not None or v.requires_grad for v in net.parameters())
        wrapper.eval()
        cached=p(x,b)
        live=wrapper(x)
        for key in ("prediction","raw_prediction","components","raw_components","state_id","effective_ranks"):
            torch.testing.assert_close(live[key],cached[key],atol=3e-5,rtol=2e-5)
        torch.testing.assert_close(live["prediction"],p(x,native,return_aux=False))
        gate=bool(p.enabled)
        p.enabled.fill_(False)
        torch.testing.assert_close(wrapper(x)["prediction"],native)
        assert not wrapper(x)["coefficients"].any()
        p.enabled.fill_(gate)
        if x.is_cuda:
            torch.cuda.reset_peak_memory_stats()
        t0=bench(lambda:base(x))
        full=bench(lambda:wrapper(x))
        fast=bench(lambda:p(x,base(x),return_aux=False))
        family=path.parent.parent.name
        src=path.parent.parent
        if str(src) not in direct_done:
            direct_done.add(str(src))
            artifact=torch.load(src/"direct.pt",weights_only=True,map_location=DEVICE)
            direct=Direct(artifact["width"],p.cfg,len(meta["columns"])).to(DEVICE).eval()
            direct.load_state_dict(artifact["weights"])
            td=bench(lambda:direct(x,base(x),p.indices),2,8)
            controls.append(dict(model=model,seed=p.seed,family=family,router=None,method="direct",batch=n,seconds=td,
                                  native_seconds=t0,warmup=2,repeats=8))
        controlbank={k:v.to(DEVICE) for k,v in p.calibration["banks"].items()}
        weights=p.calibration["ridge"].to(DEVICE)
        def control(key):
            b0=base(x)
            if key=="frozen_base":
                return b0
            m=p.experts(x,b0,p.indices)
            j,_,ood=p.route(x,b0)
            j=j.masked_fill(ood|(p.support[j]<p.cfg.min_support),0)
            if key=="ridge":
                return b0+torch.einsum("k,bkhc->bhc",weights[0],m)
            if key=="contextual_ridge":
                return b0+torch.einsum("bk,bkhc->bhc",weights[j],m)
            u=controlbank[key][j]
            return b0+(u@(u.transpose(-1,-2)@m)).sum(1)
        for key in [*controlbank,"ridge","contextual_ridge","frozen_base"]:
            tc=bench(lambda:control(key),2,8)
            controls.append(dict(model=model,seed=p.seed,family=family,router=path.parent.name,method=key,batch=n,
                                 seconds=tc,native_seconds=t0,warmup=2,repeats=8))
        out.append(dict(model=model,seed=p.seed,router=path.parent.name,checkpoint_hash=sha(ckpt),candidate_hash=tensor_hash(p.experts),
            config_hash=p.cfg.digest,native_error=float(abs(native-b).max()),
            cached_wrapped_error=float(abs(live["prediction"]-cached["prediction"]).max()),gate=gate,params=sum(t.numel() for t in p.parameters()),
            file_bytes=path.stat().st_size,batch=len(x),device=str(DEVICE),warmup=4,repeats=30,
            base_seconds=t0,wrapped_aux_seconds=full,wrapped_prediction_seconds=fast,absolute_extra_seconds=fast-t0,
            relative_factor=fast/t0,peak_gpu_bytes=torch.cuda.max_memory_allocated() if x.is_cuda else None))
    assert before==tensor_hash(net)
    write(DEST/"parity"/(model+".json"),dict(rows=out,control_timings=controls,source_sha=commit,before=before,after=tensor_hash(net),frozen=True,
                 protocol="same select batch; synchronous GPU times, 4 warmup + 30 calls; standalone after experiment jobs"))
    print(model,len(out),flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("model",choices=MODELS)
    torch.set_num_threads(2)
    check(p.parse_args().model)
