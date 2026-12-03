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
from plugin import Plugin
from native import RECIPES,sha,write
from study_v02 import load_data,DEST,MODELS,tensor_hash,DEVICE


@torch.inference_mode()
def check(model):
    folder,meta,ds=load_data(model)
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
    x,b,_,_=next(iter(DataLoader(ds["select"],batch_size=n)))
    x,b=x.to(DEVICE),b.to(DEVICE)
    base=FrozenNative(net,meta["H"],meta["target_indices"])
    native=base(x)
    torch.testing.assert_close(native,b,atol=3e-5,rtol=2e-5)
    def bench(fn):
        for _ in range(4):
            fn()
        if x.is_cuda:
            torch.cuda.synchronize()
        t=time.perf_counter()
        for _ in range(30):
            fn()
        if x.is_cuda:
            torch.cuda.synchronize()
        return (time.perf_counter()-t)/30
    out=[]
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
        out.append(dict(model=model,seed=p.seed,router=path.parent.name,checkpoint_hash=sha(ckpt),candidate_hash=tensor_hash(p.experts),
            config_hash=p.cfg.digest,native_error=float(abs(native-b).max()),
            cached_wrapped_error=float(abs(live["prediction"]-cached["prediction"]).max()),gate=gate,params=sum(t.numel() for t in p.parameters()),
            file_bytes=path.stat().st_size,batch=len(x),device=str(DEVICE),warmup=4,repeats=30,
            base_seconds=t0,wrapped_aux_seconds=full,wrapped_prediction_seconds=fast,absolute_extra_seconds=fast-t0,
            relative_factor=fast/t0,peak_gpu_bytes=torch.cuda.max_memory_allocated() if x.is_cuda else None))
    assert before==tensor_hash(net)
    write(DEST/"parity"/(model+".json"),dict(rows=out,source_sha=commit,before=before,after=tensor_hash(net),frozen=True,
                 protocol="same select batch; synchronous GPU times, 4 warmup + 30 calls; standalone after experiment jobs"))
    print(model,len(out),flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("model",choices=MODELS)
    torch.set_num_threads(2)
    check(p.parse_args().model)
