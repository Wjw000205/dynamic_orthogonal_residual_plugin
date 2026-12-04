"""Train and lock the common-anchor study without opening confirmation samples."""
import argparse
import copy
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from evaluate_v04 import digest
from factorial_v02 import generate
from native import sha,write
from oci_runtime import Bank,Model
from oci_net import Geometry
from oci_study import DEVICE,read,sync,ridge_features

OUT = Path("reports_oci_v2")
PLAN = read(OUT/"protocol.json")
REFINE = ("continue_base","direct_refine","self_refine","cross_refine")


def select_rows(data,ix):
    x,b,y,g = data
    return x[ix],b[ix],y[ix],Geometry(g.basis[ix],g.owner[ix],g.slots,g.state[ix])


def synth(task,seed,splits,bank):
    samples,axes = generate(4,seed,"core")
    result = {}
    for split in splits:
        sample = samples[split]
        x,b,y,origin = [v.to(DEVICE) for v in sample[0].tensors]
        # Construct the supplemental response from observable X,B, retaining the original noise draw.
        added = torch.zeros_like(b,dtype=torch.float64)
        if task!="core":
            f = ridge_features(x)[:,1:]
            neighbors = f.roll(-1,1) if task=="sparse_coupled" else (f.sum(1,keepdim=True)-f)/np.sqrt(3)
            directions = torch.as_tensor(axes.T,device=DEVICE)[4*(b[:,0,0]>0).long()[:,None]+torch.arange(4,device=DEVICE)]
            added = directions.mT@(.75*f.tanh()*neighbors).unsqueeze(-1)
            y = (y.double()+added).float()
        data = x,b,y,bank(x,b)
        result[split] = (data,origin)
        if split=="test":
            result["mu"] = torch.as_tensor(sample[-1],device=DEVICE).unsqueeze(-1)+added
    return result


def param_count(module):
    return sum(p.numel() for p in module.parameters())


def activate(net,phase):
    net.requires_grad_(False)
    if phase=="initial":
        net.encoder.requires_grad_(True)
        net.initial.requires_grad_(True)
    elif phase in ("base_only","role_frozen_mlp","continue_base"):
        net.base.requires_grad_(True)
    elif phase=="direct_refine":
        net.direct.requires_grad_(True)
    else:
        net.structured.requires_grad_(True)
    return net.train()


def inherit(parent,kind,seed):
    torch.manual_seed(seed+129)
    child = Model(replace(parent.spec,kind=kind)).to(DEVICE)
    child.encoder.load_state_dict(parent.encoder.state_dict())
    child.initial.load_state_dict(parent.initial.state_dict())
    if child.base is not None and parent.base is not None:
        child.base.load_state_dict(parent.base.state_dict())
    return child


def fit(path,net,phase,data,epochs,batch,seed,source):
    net = activate(net,phase)
    net.enabled.fill_(True)
    receipt = path.with_suffix(".json")
    if receipt.exists():
        saved = read(receipt)
        assert saved["sha"]==sha(path) and saved["source"]==source
        return Model.load(path).to(DEVICE)
    fit_data,val_data = data["fit"][0],data["select"][0]
    stream = torch.Generator().manual_seed(seed+9191)
    params = [p for p in net.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params,lr=.001,weight_decay=.0001)
    curve,best,steps = [],float("inf"),0
    frozen = {k:v.detach().clone() for k,v in net.named_parameters() if not v.requires_grad}
    start = sync()
    nz = set()
    for ep in range(epochs+1):
        total = 0.
        if ep:
            net.train()
            running = torch.zeros((),device=DEVICE)
            for ix in torch.randperm(len(fit_data[0]),generator=stream).to(DEVICE).split(batch):
                x,b,y,g = select_rows(fit_data,ix)
                a = net(x,b,g,"coefficients")
                loss = (a-g.columns().mT@(y-b)).square().sum()/b.numel()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                if steps in (0,1,2,11):
                    nz.update(k for k,p in net.named_parameters() if p.grad is not None and torch.any(p.grad))
                opt.step()
                steps+=1
                running+=loss.detach()*len(ix)
            total = float(running/len(fit_data[0]))
        net.eval()
        with torch.no_grad():
            vals = []
            for ix in torch.arange(len(val_data[0]),device=DEVICE).split(batch):
                x,b,y,g = select_rows(val_data,ix)
                vals.append((net(x,b,g)-y).square().mean((1,2)))
            val = torch.cat(vals).mean().item()
        if not np.isfinite(val):
            raise FloatingPointError((phase,ep,val))
        if val<best:
            state,best,epoch = copy.deepcopy(net.state_dict()),val,ep
        curve.append(dict(epoch=ep,fit=total if ep else None,select=val))
    net.load_state_dict(state)
    assert all(torch.equal(net.get_parameter(k),v) for k,v in frozen.items())
    net.enabled.fill_(best<float((val_data[1]-val_data[2]).square().mean()))
    net.save(path,source)
    ntrain = sum(p.numel() for p in params)
    write(receipt,dict(source=source,sha=sha(path),seed=seed,phase=phase,steps=steps,curve=curve,best_epoch=epoch,
          best_select=best,enabled=bool(net.enabled),trainable=ntrain,frozen=param_count(net)-ntrain,total=param_count(net),
          parameters_in_tensors_with_observed_nonzero_grad=sum(net.get_parameter(k).numel() for k in nz),
          seconds=sync()-start))
    print(path,epoch,best,flush=True)
    return net.eval()


def sources(data,bpath,parent=None):
    return dict(protocol=sha(OUT/"protocol.json"),runtime=sha("oci_runtime.py"),trainer=sha(__file__),bank=sha(bpath),
                parent=sha(parent) if parent else None,
                fit=digest(*data["fit"][0][:3],data["fit"][1]),select=digest(*data["select"][0][:3],data["select"][1]))


def lock(path,files):
    content = dict(protocol=sha(OUT/"protocol.json"),models={f.as_posix():sha(f) for f in files})
    if path.exists():
        assert read(path)==content
    else:
        write(path,content)


def main():
    files = []
    for seed in PLAN["synthetic"]["seeds"]:
        bpath = OUT/"banks"/f"core-{seed}.pt"
        bank = Bank.load(bpath).to(DEVICE)
        for task in PLAN["synthetic"]["tasks"]:
            data = synth(task,seed,("fit","select"),bank)
            folder = OUT/task/str(seed)
            anchor = folder/"base_only.pt"
            apath = OUT/"core"/str(seed)/"initial.pt"
            if task!="core":
                net = inherit(Model.load(apath),"role_frozen_mlp",seed)
                fit(anchor,net,"base_only",data,24,128,seed,sources(data,bpath,apath))
            base = Model.load(anchor).to(DEVICE)
            files.extend((anchor,bpath,apath))
            for arm in REFINE:
                kind = "role_frozen_mlp" if arm=="continue_base" else arm
                net = inherit(base,kind,seed)
                out = folder/(arm+".pt")
                fit(out,net,arm,data,16,128,seed,sources(data,bpath,anchor))
                files.append(out)
    lock(OUT/"synthetic_lock.json",files)


if __name__=="__main__":
    main()
