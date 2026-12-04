"""Four controlled readouts, reset every calendar fold. No evaluation scores in training."""
import copy
import math
import numpy as np
import torch
from native import write,sha
from native_oci_v2 import model_path
from oci_runtime import Model
from oci_study import DEVICE,read,sync
from study_oci_v2 import activate
from train_weather_stability import regressor,CASE,ROOT as OLD
from weather_split_model import make_branch
from weather_roll_data import ROOT,PLAN,Timeline,locked,encoded,unpack


def anchor_path(seed):
    return model_path(CASE,2027,"initial") if seed==2027 else OLD/"runs"/str(seed)/"initial.pt"


def folder(fold,seed,arm):
    return ROOT/fold/str(seed)/arm


def fit(fold,seed,arm,anchor,fit_data,select,slots):
    dest=folder(fold,seed,arm)
    source=dict(plan=sha(ROOT/"protocol.json"),timeline=sha(ROOT/"timeline.json"),windows=sha(ROOT/fold/"windows.json"),
                anchor=sha(anchor_path(seed)),code={k:sha(k) for k in ("oci_stable.py","oci_runtime.py","weather_split_model.py",
                       "train_weather_split.py","weather_roll_data.py","train_weather_stability.py")})
    receipt=dest/"training.json"
    if receipt.exists():
        r=read(receipt)
        assert r["source"]==source and r["chosen_sha"]==sha(dest/"selected.pt") and r["final_sha"]==sha(dest/"last.pt")
        return
    if arm=="mlp_matched":
        net=activate(regressor(anchor,arm,seed),"role_frozen_mlp")
    else:
        net=make_branch(anchor,arm,seed)
    params=[p for p in net.parameters() if p.requires_grad]
    assert not any(p.requires_grad for m in (net.encoder,net.initial) for p in m.parameters())
    assert all(torch.equal(v,net.encoder.state_dict()[k]) for k,v in anchor.encoder.state_dict().items())
    assert all(torch.equal(v,net.initial.state_dict()[k]) for k,v in anchor.initial.state_dict().items())
    net.enabled.fill_(True)
    opt=torch.optim.AdamW(params,lr=.001,weight_decay=.0001)
    rng=torch.Generator().manual_seed(seed+9191)
    trace,best,steps=[],math.inf,0
    start=sync()
    for epoch in range(7):
        train=None
        if epoch:
            net.train()
            running=fit_data[0].new_zeros(())
            for ix in torch.randperm(len(fit_data[0]),generator=rng).to(DEVICE).split(16):
                z,b,target,_,g=unpack(fit_data,ix,slots)
                coeff=net.decode(z,b,g,"coefficients")
                loss=(coeff-target).square().sum()/b.numel()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                steps+=1
                running+=loss.detach()*len(ix)
            train=(running/len(fit_data[0])).item()
        net.eval()
        with torch.inference_mode():
            errors=[]
            for ix in torch.arange(len(select[0]),device=DEVICE).split(16):
                z,b,_,y,g=unpack(select,ix,slots)
                pred=net.decode(z,b,g)
                errors.append((pred.double()-y).square().mean((1,2)))
            val=torch.cat(errors).mean().item()
        if not math.isfinite(val) or (epoch and not math.isfinite(train)):
            write(dest/"failure.json",dict(epoch=epoch,step=steps,arm=arm,source=source,reason="non-finite coefficient training or selection MSE"))
            raise FloatingPointError((fold,seed,arm,epoch))
        if val<best:
            best,chosen,selected=val,epoch,copy.deepcopy(net.state_dict())
        trace.append(dict(epoch=epoch,fit=train,select=val))
    net.save(dest/"last.pt",dict(**source,epoch=6))
    net.load_state_dict(selected)
    net.save(dest/"selected.pt",dict(**source,epoch=chosen))
    write(receipt,dict(fold=fold,seed=seed,arm=arm,source=source,steps=steps,epoch=chosen,trace=trace,
          parameters=sum(p.numel() for p in net.parameters()),trainable=sum(p.numel() for p in params),
          seconds=sync()-start,chosen_sha=sha(dest/"selected.pt"),final_sha=sha(dest/"last.pt")))
    print(fold,seed,arm,chosen,round(best,6),flush=True)


def main():
    t=Timeline()
    frozen={}
    for fold,train,val,_ in t.folds():
        for seed in (2027,2028,2029):
            anchor=Model.load(anchor_path(seed)).to(DEVICE)
            data=encoded(t,train,anchor)
            select=encoded(t,val,anchor)
            for arm in PLAN["arms"]:
                fit(fold,seed,arm,anchor,data,select,t.bank.slots)
                p=folder(fold,seed,arm)
                for file in ("training.json","selected.pt","last.pt"):
                    frozen[(p/file).as_posix()]=sha(p/file)
            del data,select
    locked(ROOT/"training_lock.json",dict(timeline=sha(ROOT/"timeline.json"),plan=sha(ROOT/"protocol.json"),files=frozen))


if __name__=="__main__":
    main()
