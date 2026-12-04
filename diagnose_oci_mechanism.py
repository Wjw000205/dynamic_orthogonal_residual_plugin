"""Paired, train/select-only interventions followed by a separately locked confirmation."""
import argparse
import copy
import math
import time
from contextlib import ExitStack
from dataclasses import replace

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from component_v06 import atomic_save
from evaluate_v04 import digest
from factorial_v02 import generate
from native import sha, write
from oci_net import Encoder, OCINet
from oci_study import (DEVICE, PRIMARY, ROOT, Control, FrozenBank, config, count,
                       read, ridge_features, ridge_predict, subset, sync)
from plugin import Plugin
from score_oci import admit

OUT = ROOT/"diagnosis"
PLAN = read(OUT/"protocol.json")
ARMS = ("role_A","role_full","role_local","extra_A","role_extra_A")
HISTORICAL = ("initial","full","local","mlp","aligned_mlp","ridge","cap1","v05")


class AuditEncoder(Encoder):
    """Expose intermediate tensors; plain mode is checked against the archived forward."""
    def __init__(self,cfg,role):
        super().__init__(cfg)
        self.role = role
        signs = [[(-1)**bin(c & j).count("1") for j in range(cfg.width)] for c in range(cfg.channels)]
        self.register_buffer("code",torch.tensor(signs,dtype=torch.float32),persistent=False)

    def inspect(self,x,b):
        n,l,_ = x.shape
        h,c = b.shape[1:]
        idx = list(self.cfg.targets)
        patches = F.pad(x.transpose(1,2),((-l)%self.cfg.patch,0),mode="replicate")
        t = self.patch(patches.unfold(-1,self.cfg.patch,self.cfg.patch))
        for conv in self.temporal:
            t = t + F.gelu(conv(F.pad(t,(0,0,1,1)).unfold(2,3,1).flatten(-2)))
        tokens = t*self.code[None,:,None] if self.role else t
        pooled = torch.einsum("ci,nipd->ncpd",self.channel[idx].softmax(-1),tokens)
        mem = (pooled+t[:,idx]).contiguous()
        pos = (torch.arange(h,device=b.device,dtype=b.dtype)+1)/h
        freq = math.pi*(pos-.5/h)[:,None]*torch.arange(1,9,device=b.device)
        features = torch.stack((b,b-x[:,-1:,idx],b.diff(dim=1,prepend=b[:,:1]),pos[None,:,None].expand_as(b)),-1)
        q = self.query(torch.cat((features,freq.cos()[None,:,None].expand(n,-1,c,-1)),-1)).transpose(1,2)
        keys = self.key(mem.reshape(-1,mem.shape[-1])).reshape_as(mem)
        attn = (q@keys.transpose(-2,-1)/math.sqrt(q.shape[-1])).softmax(-1)
        z = self.combine(torch.cat((q,attn@mem,mem.mean(2,keepdim=True).expand_as(q)),-1)).transpose(1,2)
        return t,mem,z

    def forward(self,x,b):
        return self.inspect(x,b)[-1]


def model(seed,role,local=False):
    torch.manual_seed(seed)
    net = OCINet(config("local" if local else "full"))
    enc = AuditEncoder(net.cfg,role)
    enc.load_state_dict(net.encoder.state_dict())
    net.encoder = enc
    return net.to(DEVICE)


def directory(seed,arm):
    return OUT/"runs"/str(seed)/arm


def original(seed,arm):
    return ROOT/f"runs/{seed}/{arm}/selected.pt"


def restore(seed,arm):
    data = torch.load(directory(seed,arm)/"selected.pt",map_location="cpu",weights_only=True)
    if (data["version"],data["arm"],data["seed"]) != ("oci-diagnostic-1",arm,seed):
        raise ValueError("diagnostic checkpoint identity mismatch")
    net = model(seed,data["role"],arm=="role_local").set_stage(data["stage"])
    net.load_state_dict(data["state"])
    return net.eval()


def pack(sample,bank):
    x,b,y = [v.to(DEVICE) for v in sample[0].tensors[:3]]
    return x,b,y,bank(x,b).validate()


def legacy(seed,arm):
    return OCINet.load(original(seed,arm)).to(DEVICE)


def train(seed,arm,data,bank_path):
    path = directory(seed,arm)/"selected.pt"
    record = path.with_name("training.json")
    role = arm!="extra_A"
    continuation = "extra" in arm
    correction = arm in ("role_full","role_local")
    parent = None
    if correction or arm=="role_extra_A":
        parent = directory(seed,"role_A")/"selected.pt"
    elif arm=="extra_A":
        parent = original(seed,"initial")
    sources = dict(protocol=sha(OUT/"protocol.json"),bank=sha(bank_path),parent=sha(parent) if parent else None,
                   code=sha(__file__),model=sha("oci_net.py"),fit=digest(*data["fit"][:3]),select=digest(*data["select"][:3]))
    if record.exists():
        old = read(record)
        assert old["sources"]==sources and old["sha"]==sha(path)
        return
    net = model(seed,role,arm=="role_local")
    if parent:
        previous = restore(seed,"role_A") if role else legacy(seed,"initial")
        net.load_state_dict(previous.state_dict())
    net.enabled.fill_(True)
    stage = "B" if correction else "A"
    net.set_stage(stage)
    assert count(net)==31750
    opt = torch.optim.AdamW(filter(lambda p:p.requires_grad,net.parameters()),lr=.002,weight_decay=.0001)
    n = len(data["fit"][0])
    rng = torch.Generator().manual_seed(seed+6100)
    if parent:
        for _ in range(24):
            torch.randperm(n,generator=rng)
    curve,best = [],float("inf")
    start = sync()
    for ep in range(1+(48 if continuation else 24)):
        train_value = None
        if ep:
            net.train()
            running = torch.zeros((),device=DEVICE)
            for ix in torch.randperm(n,generator=rng).to(DEVICE).split(128):
                x,b,y,g = subset(data["fit"],ix)
                error = net(x,b,g,"coefficients")-g.columns().mT@(y-b)
                loss = error.square().sum()/b.numel()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                running += loss.detach()*len(x)
            train_value = float(running/n)
        net.eval()
        with torch.no_grad():
            vals = []
            for ix in torch.arange(len(data["select"][0]),device=DEVICE).split(128):
                x,b,y,g = subset(data["select"],ix)
                vals.append((net(x,b,g)-y).square().mean((1,2)))
            val = torch.cat(vals).mean().item()
        if not math.isfinite(val):
            raise FloatingPointError((seed,arm,ep,val))
        if val<best:
            best,epoch,state = val,ep,copy.deepcopy(net.state_dict())
        curve.append(dict(epoch=ep,select=val,fit=train_value))
    net.load_state_dict(state)
    net.enabled.fill_(best<float((data["select"][1]-data["select"][2]).square().mean()))
    atomic_save(path,dict(version="oci-diagnostic-1",arm=arm,seed=seed,role=role,stage=stage,state=net.state_dict()))
    write(record,dict(sources=sources,sha=sha(path),seed=seed,arm=arm,selected_epoch=epoch,select=best,
                      gate=bool(net.enabled),curve=curve,seconds=sync()-start,torch=str(torch.__version__),
                      device=str(DEVICE),steps=ep*12,trainable=sum(p.numel() for p in net.parameters() if p.requires_grad)))
    print(seed,arm,epoch,best,flush=True)


@torch.no_grad()
def representations(net,data,plain=None):
    layers = {k:[] for k in ("separate_tokens","mixed_memory","Z","anchor")}
    labels = []
    for ix in torch.arange(len(data[0]),device=DEVICE).split(128):
        x,b,_,g = subset(data,ix)
        tokens,mem,z = net.encoder.inspect(x,b)
        if plain is not None:
            torch.testing.assert_close(z,plain.encoder(x,b),atol=1e-6,rtol=1e-5)
        a = g.columns().mT@net.initial(z).squeeze(-1)
        # Lift the anchor back to common physical coordinates across routed bases.
        for key,value in zip(layers,(tokens,mem,z,g.columns()@a)):
            layers[key].append(value.flatten(1).double())
        f = ridge_features(x)[:,1:]
        labels.append(torch.cat((f,f[:,2:3]-f[:,3:4]),1))
    return {k:torch.cat(v) for k,v in layers.items()},torch.cat(labels)


def linear_probe(x,y,xval):
    center = x.mean(0)
    scale = x.std(0,unbiased=False).clamp_min(1e-8)
    x,query = (x-center)/scale,(xval-center)/scale
    # Dual solve keeps the 4-channel pre-mix design tractable.
    regularizer = .001*len(y)
    if x.size(1)>len(y):
        gram = x@x.T
        gram.diagonal().add_(regularizer)
        w = x.T@torch.linalg.solve(gram,y-y.mean(0))
    else:
        gram = x.T@x
        gram.diagonal().add_(regularizer)
        w = torch.linalg.solve(gram,x.T@(y-y.mean(0)))
    return query@w+y.mean(0)


def probes(seed,data):
    rows = []
    for arm in ("initial","role_A"):
        net = restore(seed,arm) if arm=="role_A" else model(seed,False)
        old = legacy(seed,"initial") if arm=="initial" else None
        if old is not None:
            net.load_state_dict(old.state_dict())
        fit,y = representations(net,data["fit"],old)
        select,yv = representations(net,data["select"],old)
        for key,x in fit.items():
            pred = linear_probe(x,y,select[key])
            scores = 1-(pred-yv).square().sum(0)/(yv-yv.mean(0)).square().sum(0)
            rows.append(dict(seed=seed,arm=arm,layer=key,**dict(zip(("recent","early","ch1","ch2","contrast"),scores.tolist()))))
    return rows


def selected(seed,arm,records):
    if arm in ARMS:
        return restore(seed,arm)
    if arm in ("mlp","aligned_mlp"):
        return Control.load(original(seed,arm)).to(DEVICE)
    if arm=="ridge":
        data = torch.load(original(seed,arm),map_location=DEVICE,weights_only=True)
        return lambda x,b,g:ridge_predict(data["weights"]*data["enabled"],x,b,g)
    if arm in ("cap1","v05"):
        net = Plugin.load(next(r["path"] for r in records if (r["seed"],r["arm"])==(seed,arm))).to(DEVICE).eval()
        return lambda x,b,g:net(x,b,return_aux=False)
    return legacy(seed,arm)


def remove_message(module,args,out):
    a = args[2]
    _,birth,pi = out
    return a+birth,birth,pi


def remove_birth(module,args,out):
    updated,birth,pi = out
    return updated-birth,torch.zeros_like(birth),pi


@torch.no_grad()
def measure(seed,arm,net,data,mu,axes,action="intact"):
    result = []
    with ExitStack() as hooks:
        if action=="no_radial":
            hooks.enter_context(net.radial.register_forward_hook(lambda m,args,v:torch.zeros_like(v)))
        elif action in ("no_vector","no_generation"):
            for block in net.blocks:
                hooks.enter_context(block.register_forward_hook(remove_message if action=="no_vector" else remove_birth))
        for ix in torch.arange(len(mu),device=DEVICE).split(64):
            x,b,y,g = subset(data,ix)
            u = g.columns().double()
            delta = (net(x,b,g).double()-b)
            target = u.mT@mu[ix]
            err = u@(u.mT@delta-target)
            state = (b[:,0,0]>0).long()
            active = axes.T[4*state[:,None]+torch.arange(4,device=DEVICE)].transpose(1,2)
            directional = (active.mT@err).squeeze(-1).square()/b.size(1)
            remainder = err-active@(active.mT@err)
            signal = (u.mT@delta-target).square().sum((1,2))/b.size(1)
            other = remainder.square().mean((1,2))
            torch.testing.assert_close(signal,directional.sum(1)+other,rtol=3e-5,atol=3e-7)
            cols = dict(signal=signal,mse=(b+delta-y).square().mean((1,2)),mae=(b+delta-y).abs().mean((1,2)),
                        state=state,route=g.state,other=other)
            cols.update({k:v for k,v in zip(("recent","early","ch1","ch2"),directional.T)})
            result.append(pd.DataFrame({k:v.cpu().numpy() for k,v in cols.items()}).assign(
                origin=ix.cpu().numpy(),seed=seed,arm=arm,action=action))
    return pd.concat(result,ignore_index=True)


def main():
    records = admit()
    probe_rows = []
    split_rows = []
    for seed in PRIMARY:
        path = ROOT/f"bank-{seed}.pt"
        bank = FrozenBank.load(path).to(DEVICE)
        samples,axes = generate(4,seed,"core")
        for split in ("fit","select"):
            rec = read(original(seed,"full").with_name("training.json"))
            assert digest(*samples[split][0].tensors)==rec["sources"]["samples"][split]
        data = {k:pack(samples[k],bank) for k in ("fit","select")}
        for arm in ARMS:
            train(seed,arm,data,path)
        probe_rows.extend(probes(seed,data))
        for arm in ("initial","full","role_A","role_full","extra_A","role_extra_A"):
            net = selected(seed,arm,records)
            for split in data:
                mu = torch.tensor(samples[split][-1],device=DEVICE).unsqueeze(-1)
                f = measure(seed,arm,net,data[split],mu,torch.tensor(axes,device=DEVICE))
                split_rows.append(dict(seed=seed,arm=arm,split=split,signal=f.signal.mean(),mse=f.mse.mean()))
    pd.DataFrame(probe_rows).to_csv(OUT/"probes.csv",index=False)
    pd.DataFrame(split_rows).to_csv(OUT/"fit_select.csv",index=False)
    validate = [dict(seed=s,arm=a,sha=sha(directory(s,a)/"selected.pt")) for s in PRIMARY for a in ARMS]
    lock = OUT/"lock.json"
    payload = dict(new=validate,original=sha(ROOT/"admitted.json"),plan=sha(OUT/"protocol.json"))
    if lock.exists():
        assert read(lock)==payload
    else:
        write(lock,payload)
    sample,axes = generate(4,PLAN["confirmation_seed"],"core")
    test = sample["test"]
    mu = torch.tensor(test[-1],device=DEVICE).unsqueeze(-1)
    frames = []
    for seed in PRIMARY:
        bank = FrozenBank.load(ROOT/f"bank-{seed}.pt").to(DEVICE)
        data = pack(test,bank)
        for arm in HISTORICAL+ARMS:
            net = selected(seed,arm,records)
            actions = ("intact","no_vector","no_generation","no_radial") if arm in ("full","role_full") else ("intact",)
            for action in actions:
                frames.append(measure(seed,arm,net,data,mu,torch.tensor(axes,device=DEVICE),action))
    df = pd.concat(frames,ignore_index=True)
    assert not df.duplicated(["seed","arm","action","origin"]).any()
    df.to_csv(OUT/"origins.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    keys = ["signal","mse","mae","recent","early","ch1","ch2","other"]
    df.groupby(["seed","arm","action"])[keys].mean().to_csv(OUT/"per_seed.csv")
    df.groupby(["arm","action"])[keys].mean().to_csv(OUT/"summary.csv")
    df.groupby(["seed","arm","action","state","route"]).signal.agg(["size","mean"]).to_csv(OUT/"states.csv")
    wide = df.pivot(index=["origin","seed"],columns=["arm","action"],values="signal")
    paired = []
    for left,right in [("full","role_full"),("initial","role_A"),("role_A","role_full"),("role_local","role_full"),
                       ("local","full"),("initial","extra_A"),("role_A","role_extra_A"),("cap1","role_full"),
                       ("v05","role_full"),("aligned_mlp","role_full")]:
        delta = (wide[left,"intact"]-wide[right,"intact"]).groupby("origin").mean()
        se = delta.sem()
        paired.append(dict(left=left,right=right,mean=delta.mean(),lower=delta.mean()-1.96*se,upper=delta.mean()+1.96*se,n=len(delta)))
    pd.DataFrame(paired).to_csv(OUT/"paired.csv",index=False)
    write(OUT/"receipt.json",dict(lock=sha(lock),sample=digest(*test[0].tensors),mu=digest(test[-1]),
          source=sha(__file__),origins=sha(OUT/"origins.csv.gz"),rows=len(df),origins_per_model=len(mu)))


if __name__=="__main__":
    main()

