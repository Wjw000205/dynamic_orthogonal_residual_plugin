"""Fixed-bank synthetic study. Train and select without calling the scoring entry point."""
import argparse
import copy
import json
import time
from dataclasses import asdict, replace
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from component_v06 import atomic_save
from diagnose_independence import baseline
from evaluate_v04 import digest
from factorial_v02 import generate
from native import sha, write
from oci_net import Config, Geometry, OCINet, VERSION
from plugin import context

ROOT = Path("reports_oci")
PLAN = json.loads((ROOT/"protocol.json").read_text())
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
PRIMARY = PLAN["primary"]
SEEDS = list(map(int, PLAN["replicates"]))
EXTRA = ["no_birth","plain","frozen_mlp","single"]
CORE = ["initial","full","local","mlp","aligned_mlp","ridge"]


def sync():
    if DEVICE.type == "cuda":
        torch.cuda.synchronize()
    return time.perf_counter()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def geometry_seed(seed):
    return PLAN["replicates"][str(seed)]


class FrozenBank(nn.Module):
    """Export only union, owner and routing statistics. No legacy encoder or heads."""
    def __init__(self, tensors, meta):
        super().__init__()
        for key, value in tensors.items():
            self.register_buffer(key,value)
        self.meta = meta
        self.slots = int(self.owner.max())+1

    def forward(self, x, b, single=False):
        length = self.meta["context_window"]
        z = (context(x[:,-length:] if length else x,b,self.meta["indices"])-self.mean)/self.std
        if len(self.centers):
            dist, cluster = torch.cdist(z,self.centers,compute_mode="donot_use_mm_for_euclid_dist").min(1)
            j = cluster+1
            state = j.masked_fill((dist>self.cutoff) | (self.support[j]<self.meta["min_support"]),0)
        else:
            state = torch.zeros(len(x),dtype=torch.long,device=x.device)
        if self.meta["global"]:
            state = torch.zeros_like(state)
        ids = self.owner[state]
        if single:
            ids = ids.clamp(max=0)
        return Geometry(self.union[state],ids,1 if single else self.slots,state)

    @classmethod
    def load(cls,path):
        data = torch.load(path,map_location="cpu",weights_only=True)
        if data["version"] != VERSION+"/bank":
            raise ValueError("invalid geometry bank")
        return cls(data["tensors"],data["meta"])


def bank_for(seed, root):
    path = root/f"bank-{seed}.pt"
    parent, archive = baseline(seed)
    source = sha(archive)
    if not path.exists():
        tensors = {k:getattr(parent,k).cpu() for k in ("union","owner","mean","std","cutoff","support")}
        tensors["centers"] = parent.centers[:int(parent.nproto)].cpu()
        meta = dict(indices=parent.indices,context_window=parent.cfg.context_window,
                    min_support=parent.cfg.min_support,source=source,scale=parent.meta.get("scale"))
        meta["global"] = parent.frame_policy=="global"
        atomic_save(path,dict(version=VERSION+"/bank",tensors=tensors,meta=meta))
    bank = FrozenBank.load(path).to(DEVICE)
    assert bank.meta["source"]==source
    return bank,parent


def config(mode):
    dim = PLAN["dimensions"]
    return Config(4,(0,),width=dim["width"],patch=dim["patch"],descriptor=dim["descriptor"],
                  vectors=dim["vector_features"],tau=PLAN["tau"],mode=mode)


def count(net):
    return sum(p.numel() for p in net.parameters())


class Direct(nn.Module):
    """Fixed-schema control. Regress actual routed coordinates, or align a shared time readout."""
    def __init__(self, inputs, hidden, output):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(inputs,hidden),nn.GELU(),nn.Linear(hidden,hidden),
                                 nn.GELU(),nn.Linear(hidden,output))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, features):
        return self.net(features)


class Control(nn.Module):
    def __init__(self, arm, states, rank, hidden=None):
        super().__init__()
        self.arm, self.states, self.rank = arm, states, rank
        self.register_buffer("enabled",torch.tensor(True))
        self.encoder = None
        self.initial = None
        ref = OCINet(config("full"))
        if arm=="frozen_mlp":
            self.encoder, self.initial = ref.encoder, ref.initial
            self.encoder.requires_grad_(False)
            self.initial.requires_grad_(False)
        budget = count(ref) - (count(self.encoder)+count(self.initial) if self.encoder else 0)
        inputs = (16*ref.cfg.width if self.encoder else 96*4+16) + states
        output = rank if arm=="mlp" else 16
        if hidden is None:
            hidden = min(range(2,512),key=lambda w:abs((inputs+1)*w+(w+1)*w+(w+1)*output-budget))
        self.hidden = hidden
        self.direct = Direct(inputs,hidden,output)

    def forward(self,x,b,g,coeff=False):
        z = self.encoder(x,b) if self.encoder else None
        features = z.flatten(1) if z is not None else torch.cat((x.flatten(1),b.flatten(1)),1)
        features = torch.cat((features,F.one_hot(g.state,self.states).to(x)),1)
        out = self.direct(features).unsqueeze(-1)
        u = g.columns()
        if self.arm!="mlp":
            out = u.mT @ out
        if z is not None:
            out = out + u.mT @ self.initial(z).squeeze(-1)
        out = out * (g.owner>=0).unsqueeze(-1) * self.enabled
        return out if coeff else b+u@out

    def save(self,path):
        atomic_save(path,dict(version=VERSION+"/control",args=(self.arm,self.states,self.rank,self.hidden),state=self.state_dict()))

    @classmethod
    def load(cls,path):
        data = torch.load(path,map_location="cpu",weights_only=True)
        if data["version"]!=VERSION+"/control":
            raise ValueError("invalid control checkpoint")
        model = cls(*data["args"])
        model.load_state_dict(data["state"])
        return model.eval()


def ridge_features(x):
    return torch.stack((torch.ones_like(x[:,0,0]),x[:,-4:,0].mean(1),x[:,:6,0].mean(1),
                        x[:,:,1].mean(1),x[:,:,2].mean(1)),1).double()


def ridge_predict(weights,x,b,g):
    state = (b[:,0,0]>0).long()
    field = (ridge_features(x)[:,None] @ weights[state]).transpose(1,2).to(x)
    u = g.columns()
    return b+u@(u.mT@field)


def dataset(parent,bank,sample):
    x,b,y,_ = sample[0].tensors
    x,b,y = [v.to(DEVICE) for v in (x,b,y)]
    with torch.no_grad():
        g = bank(x,b).validate()
        ref = parent.encode(x,b)[2]
        assert torch.equal(ref,g.state)
    return x,b,y,g


def subset(data,ids,single=False):
    x,b,y,g = data
    owner = g.owner[ids]
    geo = Geometry(g.basis[ids],owner.clamp(max=0) if single else owner,1 if single else g.slots,g.state[ids])
    return x[ids],b[ids],y[ids],geo


def wrapper(net,x,b,g,coef):
    return net(x,b,g,"coefficients" if coef else False) if isinstance(net,OCINet) else net(x,b,g,coef)


def fit_arm(seed,arm,root,data,bank,epochs,source_ids):
    dest = root/"runs"/str(seed)/arm
    path = dest/"selected.pt"
    receipt = dest/"training.json"
    if receipt.exists():
        rec = read(receipt)
        assert sha(path)==rec["checkpoint"] and rec["sources"]==source_ids
        return
    torch.manual_seed(seed)
    x,b,y,g = data["fit"]
    start = sync()
    if arm=="ridge":
        f = ridge_features(x)
        w = []
        for sign in (False,True):
            sel = ((b[:,0,0]>0)==sign)
            v = f[sel]
            w.append(torch.linalg.solve(v.T@v+.001*torch.eye(v.shape[1],device=v.device,dtype=v.dtype),
                                        v.T@(y-b)[sel,:,0].double()))
        weights = torch.stack(w)
        xv,bv,yv,gv = data["select"]
        val = (ridge_predict(weights,xv,bv,gv)-yv).square().mean().item()
        enabled = val < (yv-bv).square().mean().item()
        atomic_save(path,dict(version=VERSION+"/ridge",weights=weights.cpu(),enabled=enabled))
        write(receipt,dict(checkpoint=sha(path),sources=source_ids,seconds=sync()-start,fit_parameters=weights.numel(),
                           frozen_parameters=0,total_parameters=weights.numel(),best_select=val,enabled=enabled))
        return

    is_control = arm in ("mlp","aligned_mlp","frozen_mlp")
    if is_control:
        net = Control(arm,len(bank.support),bank.union.shape[-1])
    else:
        net = OCINet(config(arm if arm in ("local","plain","no_birth") else "full"))
    parent_seconds = 0.
    if arm not in ("initial","mlp","aligned_mlp"):
        initial = dest.parent/"initial"
        anchor = OCINet.load(initial/"selected.pt")
        net.encoder.load_state_dict(anchor.encoder.state_dict())
        net.initial.load_state_dict(anchor.initial.state_dict())
        parent_seconds = read(initial/"training.json")["seconds"]
    if not is_control:
        net.set_stage("A" if arm=="initial" else ("C" if arm=="joint" else "B"))
    net.to(DEVICE)
    if arm=="joint":
        net.load_state_dict(OCINet.load(dest.parent/"full"/"selected.pt").state_dict())
        net.enabled.fill_(True)
        parent_seconds += read(dest.parent/"full"/"training.json")["seconds"]

    opt = torch.optim.AdamW(filter(lambda v:v.requires_grad,net.parameters()),lr=.002,weight_decay=.0001)
    stream = torch.Generator().manual_seed(seed+6100)
    # The B optimizer starts on the minibatch sequence following the A budget.
    if parent_seconds:
        for _ in range(epochs["initial"]):
            torch.randperm(len(x),generator=stream)
    curve = []
    best,best_epoch = float("inf"),None
    selected = None
    single = arm=="single"
    def validate():
        net.eval()
        with torch.no_grad():
            values = []
            for ids in torch.arange(len(data["select"][0]),device=DEVICE).split(128):
                xv,bv,yv,gv = subset(data["select"],ids,single)
                values.append((wrapper(net,xv,bv,gv,False)-yv).square().mean((1,2)))
            return torch.cat(values).mean().item()

    batches = 0
    for ep in range(epochs[arm]+1):
        train_loss = None
        if ep:
            net.train()
            running = x.new_zeros(())
            for ids in torch.randperm(len(x),generator=stream).to(DEVICE).split(PLAN["batch"]):
                xt,bt,yt,gt = subset(data["fit"],ids,single)
                a = wrapper(net,xt,bt,gt,True)
                target = gt.columns().mT @ (yt-bt)
                loss = (a-target).square().sum()/bt.numel()
                if arm=="joint":
                    loss = (bt+gt.columns()@a-yt).square().mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                running += loss.detach()*len(ids)
                batches += 1
            train_loss = (running/len(x)).item()
        val = validate()
        if not torch.isfinite(torch.tensor(val)):
            raise FloatingPointError((arm,seed,ep,val))
        curve.append(dict(epoch=ep,fit=train_loss,select=val))
        if val < best:
            selected,best,best_epoch = copy.deepcopy(net.state_dict()),val,ep
    net.load_state_dict(selected)
    enabled = best < (data["select"][2]-data["select"][1]).square().mean().item()
    net.enabled.fill_(enabled)
    net.save(path)
    trained = sum(p.numel() for p in net.parameters() if p.requires_grad)
    write(receipt,dict(checkpoint=sha(path),sources=source_ids,arm=arm,seed=seed,best_select=best,
                       enabled=enabled,best_epoch=best_epoch,curve=curve,steps=batches,seconds=sync()-start,
                       preceding_seconds=parent_seconds,fit_parameters=trained,frozen_parameters=count(net)-trained,
                       total_parameters=count(net),geometry_parameters=0,
                       anchor_sha=sha(dest.parent/"initial"/"selected.pt") if parent_seconds else None))
    print(seed,arm,best_epoch,round(best,7),round(sync()-start,2),flush=True)


def run(args):
    root = ROOT/"smoke" if args.smoke else ROOT
    seeds = args.seeds or ([2027] if args.smoke else SEEDS)
    arms = args.arms or CORE
    epochs = {k:(1 if args.smoke else PLAN["epochs_B"]) for k in CORE+EXTRA+["joint"]}
    for k in ("mlp","aligned_mlp"):
        epochs[k] = 2 if args.smoke else PLAN["epochs_mlp"]
    for seed in seeds:
        gs = geometry_seed(seed)
        bank,parent = bank_for(gs,root)
        samples = generate(4,gs,"core")[0]
        hashes = {k:digest(*samples[k][0].tensors) for k in ("fit","select")}
        match = read(Path(f"reports_cap1_control/runs/{gs}/cap1_fixed/matching.json"))
        assert all(match["samples"][k]==v for k,v in hashes.items())
        data = {k:dataset(parent,bank,samples[k]) for k in hashes}
        sources = dict(samples=hashes,geometry=sha(root/f"bank-{gs}.pt"),geometry_seed=gs,plan=sha(ROOT/"protocol.json"),
                       model_code=sha("oci_net.py"),trainer_code=sha(__file__),torch=str(torch.__version__),
                       device=torch.cuda.get_device_name() if DEVICE.type=="cuda" else "cpu")
        for arm in arms:
            try:
                fit_arm(seed,arm,root,data,bank,epochs,sources)
            except Exception as exc:
                write(root/"runs"/str(seed)/arm/"failure.json",dict(reason=repr(exc),sources=sources))
                raise


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds",type=int,nargs="+",choices=SEEDS)
    parser.add_argument("--arms",nargs="+",choices=CORE+EXTRA+["joint"])
    parser.add_argument("--smoke",action="store_true")
    run(parser.parse_args())

