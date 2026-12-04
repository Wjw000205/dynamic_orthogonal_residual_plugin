"""Matched Weather fits and chronological gate calibration, independent of suffix scoring."""
import argparse
import copy
from dataclasses import replace
import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from native import sha,write
from native_oci_v2 import export_bank,windows,model_path
from oci_net import Geometry
from oci_runtime import Model,BaseReadout
from oci_study import DEVICE,read,sync
from study_oci_v2 import activate,inherit,select_rows,param_count
from oci_stable import StableModel
from weather_gate import calibration_policy

ROOT=Path("reports_weather_stability")
PLAN=read(ROOT/"protocol.json")
CASE=PLAN["case"]
H=96


def output(seed):
    return ROOT/"runs"/str(seed)


def load_arm(path,arm):
    cls=StableModel if arm=="stable_full" else Model
    return cls.load(path).to(DEVICE).eval()


def regressor(anchor,arm,seed):
    if arm in ("stable_full","unstable_full"):
        ref=inherit(anchor,"role_full",seed)
        if arm=="unstable_full":
            return ref
        net=StableModel(ref.spec).to(DEVICE)
        net.load_state_dict(ref.state_dict())
        return net
    spec=replace(anchor.spec,kind="role_frozen_mlp")
    if arm=="mlp_matched":
        target=param_count(inherit(anchor,"role_full",seed).structured)
        def params(w):
            return (spec.horizon*spec.width+spec.states+1)*w+(w+1)*w+(w+1)*spec.horizon
        width=min(range(1,128),key=lambda w:abs(params(w)-target))
        spec=replace(spec,hidden=width)
    torch.manual_seed(seed+129)
    net=Model(spec).to(DEVICE)
    net.encoder.load_state_dict(anchor.encoder.state_dict())
    net.initial.load_state_dict(anchor.initial.state_dict())
    return net


def risks(net,data):
    rows=[]
    with torch.inference_mode():
        for ix in torch.arange(len(data[0]),device=DEVICE).split(16):
            x,b,y,g=select_rows(data,ix)
            pred=net(x,b,g)
            err=(pred.double()-y.double())
            rows.append(torch.stack((err.square().mean((1,2)),err.abs().mean((1,2))),1))
    return torch.cat(rows).cpu().numpy()


def fit(seed,arm,net,datasets,parent,bank_path):
    path=output(seed)/(arm+".pt")
    receipt=path.with_suffix(".json")
    fit_data,select_data=datasets
    source=dict(protocol=sha(ROOT/"protocol.json"),bank=sha(bank_path),parent=sha(parent) if parent else None,
                trainer=sha(__file__),stable_code=sha("oci_stable.py"),runtime=sha("oci_runtime.py"))
    if receipt.exists():
        rec=read(receipt)
        if rec["sources"]!=source or sha(path)!=rec["sha"]:
            raise ValueError("run identity mismatch")
        return load_arm(path,arm)
    phase="initial" if arm=="initial" else ("role_full" if arm.endswith("full") else "role_frozen_mlp")
    activate(net,phase)
    net.enabled.fill_(True)
    frozen={k:v.detach().clone() for k,v in net.named_parameters() if not v.requires_grad}
    params=[p for p in net.parameters() if p.requires_grad]
    optimizer=torch.optim.AdamW(params,lr=.001,weight_decay=.0001)
    rng=torch.Generator().manual_seed(seed+9191)
    best=math.inf
    selected=None
    steps=0
    failure=None
    trace=[]
    max_coef=0.
    start=sync()
    for epoch in range(7):
        train_value=None
        if epoch:
            net.train()
            accumulated=0.
            for batch,ix in enumerate(torch.randperm(len(fit_data[0]),generator=rng).to(DEVICE).split(16),1):
                x,b,y,g=select_rows(fit_data,ix)
                a=net(x,b,g,"coefficients")
                loss=(a-g.columns().mT@(y-b)).square().sum()/b.numel()
                value=float(a.detach().abs().max())
                if math.isfinite(value):
                    max_coef=max(max_coef,value)
                failure_info=dict(epoch=epoch,batch=batch,max_abs_coef=value if math.isfinite(value) else None)
                if not torch.isfinite(loss):
                    failure=dict(**failure_info,reason="nonfinite FP32 coefficient loss")
                    break
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                if any(not p.grad.isfinite().all() for p in params if p.grad is not None):
                    failure=dict(**failure_info,reason="nonfinite gradient")
                    break
                optimizer.step()
                if any(not p.isfinite().all() for p in params):
                    failure=dict(**failure_info,reason="nonfinite updated weight")
                    break
                steps+=1
                accumulated+=loss.item()*len(ix)
            if failure:
                break
            train_value=accumulated/len(fit_data[0])
        val=float(risks(net.eval(),select_data)[:,0].mean())
        if not math.isfinite(val):
            failure=dict(epoch=epoch,reason="nonfinite selection MSE")
            break
        trace.append(dict(epoch=epoch,fit=train_value,select=val))
        if val<best:
            best,chosen,selected=val,epoch,copy.deepcopy(net.state_dict())
    if selected is None:
        raise RuntimeError("no finite selection candidate including epoch 0")
    net.load_state_dict(selected)
    assert all(torch.equal(v,net.get_parameter(k)) for k,v in frozen.items())
    # Raw model stays enabled; the independent calendar gate is bound later.
    net.save(path,source)
    write(receipt,dict(sha=sha(path),sources=source,phase=phase,epoch=chosen,select=best,steps=steps,
          max_abs_training_coef=max_coef,trace=trace,failure=failure,trainable=sum(p.numel() for p in params),
          total=param_count(net),seconds=sync()-start))
    print(seed,arm,chosen,steps,best,failure,flush=True)
    return net.eval()


def calendar(meta):
    split=meta["splits"]["test"]
    start,stop=split["start"],split["stop"]
    width=int(.40*(stop-start)/8)
    return start+np.arange(9)*width,stop


def period_data(cache,meta,bank,start,stop):
    for f in ("test.npy","test_origins.npy"):
        assert sha(cache/f)==meta["files"][f]
    origins=np.load(cache/"test_origins.npy")
    take=np.flatnonzero((origins>=start)&(origins+H<=stop))
    o=origins[take]
    assert np.array_equal(o,np.arange(start,stop-H+1))
    s=np.load(cache/"series.npy",mmap_mode="r")
    x=torch.from_numpy(s[o[:,None]+np.arange(-meta["L"],0)]).to(DEVICE)
    b=torch.from_numpy(np.load(cache/"test.npy",mmap_mode="r")[take]).to(DEVICE)
    y=torch.from_numpy(s[o[:,None]+np.arange(H)][:,:,meta["target_indices"]]).to(DEVICE)
    gs=[bank(xx,bb) for xx,bb in zip(x.split(32),b.split(32))]
    g=Geometry(torch.cat([p.basis for p in gs]),torch.cat([p.owner for p in gs]),bank.slots,torch.cat([p.state for p in gs]))
    return (x,b,y,g),o


def base_risks(data):
    err=data[1].double()-data[2].double()
    return torch.stack((err.square().mean((1,2)),err.abs().mean((1,2))),1).cpu().numpy()


def seal(path,record):
    if path.exists():
        if read(path)!=record:
            raise ValueError(f"existing lock differs: {path}")
    else:
        write(path,record)


def training():
    cache,meta,_,bp,bank=export_bank(CASE)
    sets=[windows(cache,meta,k,n,bank)[0] for k,n in (("fit",384),("select",256))]
    archived=model_path(CASE,2027,"initial")
    old=Model.load(archived).to(DEVICE)
    paths={}
    for seed in PLAN["seeds"]:
        if seed==2027:
            anchor=old
            apath=archived
            assert sha(archived)==read(archived.with_suffix(".json"))["sha"]
        else:
            torch.manual_seed(seed)
            anchor=fit(seed,"initial",Model(old.spec).to(DEVICE),sets,None,bp)
            apath=output(seed)/"initial.pt"
        paths[str(apath)]=sha(apath)
        for arm in PLAN["arms"]:
            fit(seed,arm,regressor(anchor,arm,seed),sets,apath,bp)
            p=output(seed)/(arm+".pt")
            paths[str(p)]=sha(p)
    seal(ROOT/"training_lock.json",dict(protocol=sha(ROOT/"protocol.json"),bank=sha(bp),models=paths))


def check_training(bp):
    lock=read(ROOT/"training_lock.json")
    assert lock["protocol"]==sha(ROOT/"protocol.json") and lock["bank"]==sha(bp)
    assert all(sha(p)==v for p,v in lock["models"].items())


def calibration():
    cache,meta,_,bp,bank=export_bank(CASE)
    check_training(bp)
    edges,stop=calendar(meta)
    data,origins=period_data(cache,meta,bank,edges[0],edges[-1])
    b=base_risks(data)[:,0]
    decisions={}
    folds=[]
    origins_frames=[]
    for seed in PLAN["seeds"]:
        for arm in PLAN["arms"]:
            model=load_arm(output(seed)/(arm+".pt"),arm)
            risk=risks(model,data)[:,0]
            origins_frames.append(pd.DataFrame(dict(seed=seed,arm=arm,origin=origins,base_mse=b,raw_mse=risk)))
            for end in range(4,9):
                inside=(origins>=edges[end-4])&(origins+H<=edges[end])
                policy=calibration_policy(origins[inside],b[inside],risk[inside],H)
                if end==8:
                    # Save deployable gate, integrity-bound to this model and period decision.
                    dest=output(seed)/(arm+"_deploy.pt")
                    if not dest.exists():
                        model.enabled.fill_(policy["enabled"])
                        model.save(dest,dict(raw=sha(output(seed)/(arm+".pt")),gate=policy,gate_code=sha("weather_gate.py")))
                    deployed=load_arm(dest,arm)
                    assert bool(deployed.enabled)==policy["enabled"]
                    decisions[f"{seed}/{arm}"]=dict(policy=policy,deploy=sha(dest),raw=sha(output(seed)/(arm+".pt")))
                else:
                    future=(origins>=edges[end])&(origins+H<=edges[end+1])
                    gain=float((b[future]-risk[future]).mean())
                    folds.append(dict(seed=seed,arm=arm,next_period=end+1,start=int(edges[end]),stop=int(edges[end+1]),
                          n=int(future.sum()),enabled=policy["enabled"],mean_enabled=policy["mean_gate_enabled"],
                          positive_periods=policy["positive_periods"],raw_forward_gain=gain,
                          applied_gain=gain*policy["enabled"],mean_gate_gain=gain*policy["mean_gate_enabled"]))
    pd.DataFrame(folds).to_csv(ROOT/"rolling_calibration.csv",index=False)
    pd.concat(origins_frames).to_csv(ROOT/"calibration_origins.csv.gz",index=False)
    seal(ROOT/"deployment_lock.json",dict(training_lock=sha(ROOT/"training_lock.json"),gate_code=sha("weather_gate.py"),
         calibration_edges=edges.tolist(),suffix_stop=stop,decisions=decisions))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("action",choices=["train","calibrate"])
    args=p.parse_args()
    (training if args.action=="train" else calibration)()
