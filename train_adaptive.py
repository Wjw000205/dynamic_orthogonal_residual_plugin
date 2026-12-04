"""Train independent bounded readouts. The encoder, bank and native base are frozen."""
import copy
import math
import torch

from adaptive_data import OUT,PLAN,Extension
from adaptive_experts import ExpertBank
from adaptive_policy import group_geometry,GROUPING
from component_v06 import atomic_save
from native import sha,write
from oci_runtime import Model
from oci_study import DEVICE,read,sync
from train_weather_split import anchor_path
from train_weather_stability import regressor
from weather_roll_data import locked,encoded,unpack

EXTRA="flat_mlp"
VERSION="fixed-bank-experts-1"


def architecture(name,bank):
    family=GROUPING[name]
    kind="linear_pair" if "linear" in name else "tcn_pair" if "tcn" in name else name
    return dict(kind=kind,slots={"owner":bank.slots,"union":1,"atomic":bank.union.size(2)}[family],
                width=32,states=len(bank.support),budget=16000)


def coefficients(model,name,z,b,g):
    if name==EXTRA:
        return model.decode(z,b,g,"coefficients")
    return model(z,group_geometry(g,name))


def load_head(path,device):
    data=torch.load(path,map_location="cpu",weights_only=True)
    if data["version"]!=VERSION:
        raise ValueError("wrong readout version")
    model=ExpertBank(**data["args"])
    model.load_state_dict(data["state"])
    return model.to(device).eval()


def fit(root,name,seed,anchor,bank,train,select,identity):
    path=root/(name+".pt")
    receipt=path.with_suffix(".json")
    if receipt.exists():
        r=read(receipt)
        assert r["sha"]==sha(path) and r["inputs"]==identity
        return
    torch.manual_seed(seed+129)
    if name==EXTRA:
        net=regressor(anchor,"mlp_matched",seed)
        net.requires_grad_(False)
        net.base.requires_grad_(True)
    else:
        args=architecture(name,bank)
        net=ExpertBank(**args).to(DEVICE)
    params=[p for p in net.parameters() if p.requires_grad]
    opt=torch.optim.AdamW(params,lr=.001,weight_decay=.0001)
    stream=torch.Generator().manual_seed(seed+9191)
    steps=0
    best=math.inf
    curve=[]
    start=sync()
    for ep in range(7):
        fit_loss=None
        if ep:
            net.train()
            running=torch.zeros((),device=DEVICE)
            for ix in torch.randperm(len(train[0]),generator=stream).to(DEVICE).split(16):
                z,b,target,_,g=unpack(train,ix,bank.slots)
                a=coefficients(net,name,z,b,g)
                loss=(a-target).square().sum()/b.numel()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                steps+=1
                running+=loss.detach()*len(ix)
            fit_loss=float(running/len(train[0]))
        net.eval()
        with torch.no_grad():
            scores=[]
            for ix in torch.arange(len(select[0]),device=DEVICE).split(32):
                z,b,_,y,g=unpack(select,ix,bank.slots)
                a=coefficients(net,name,z,b,g)
                scores.append((b.double()+g.columns().double()@a.double()-y).square().mean((1,2)))
            mse=float(torch.cat(scores).mean())
        if not math.isfinite(mse) or (ep and not math.isfinite(fit_loss)):
            write(root/(name+"_failure.json"),dict(epoch=ep,steps=steps,reason="nonfinite fit or selection loss"))
            raise FloatingPointError(path)
        curve.append(dict(epoch=ep,fit=fit_loss,select=mse))
        if mse<best:
            best,epoch,state=mse,ep,copy.deepcopy(net.state_dict())
    net.load_state_dict(state)
    if name==EXTRA:
        net.save(path,identity)
    else:
        atomic_save(path,dict(version=VERSION,name=name,args=args,state=state,inputs=identity))
    write(receipt,dict(name=name,inputs=identity,sha=sha(path),epoch=epoch,select=best,steps=steps,curve=curve,
                       trainable=sum(p.numel() for p in params),seconds=sync()-start))


def main():
    timeline=Extension()
    hashes={}
    code={f:sha(f) for f in ("train_adaptive.py","adaptive_data.py","adaptive_experts.py","adaptive_policy.py",
                            "oci_runtime.py","weather_roll_data.py")}
    for fold,train_ids,val_ids,_,_,_ in timeline.folds():
        for seed in PLAN["seeds"]:
            root=OUT/fold/str(seed)
            anchor=Model.load(anchor_path(seed)).to(DEVICE)
            assert anchor.spec.bank_sha==timeline.identity["bank"]
            ident=dict(fold=fold,seed=seed,anchor=sha(anchor_path(seed)),bank=anchor.spec.bank_sha,
                       timeline=sha(OUT/"timeline.json"),windows=sha(root.parent/"windows.json"),code=code)
            train=encoded(timeline,train_ids,anchor)
            val=encoded(timeline,val_ids,anchor)
            for name in PLAN["candidates"]+[EXTRA]:
                fit(root,name,seed,anchor,timeline.bank,train,val,ident)
                for suffix in (".pt",".json"):
                    p=root/(name+suffix)
                    hashes[p.as_posix()]=sha(p)
            del train,val
            print(fold,seed,"trained",flush=True)
    locked(OUT/"training_lock.json",dict(protocol=sha(OUT/"protocol.json"),files=hashes))


if __name__=="__main__":
    main()
