"""Retrospective Weather control for independent optimization and epoch selection.

Replay the archived private owner banks with *separate* optimizers and losses,
then pick epochs at bank, slot or route-slot resolution on historical select only.
The evaluation panel has already been inspected in the original study.
"""
import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from adaptive_data import OUT, PLAN
from adaptive_experts import ExpertBank
from adaptive_policy import POOLS
from native import sha, write
from oci_runtime import Model
from oci_study import DEVICE, read
from replay_adaptive import Archive
from select_adaptive import verify
from summarize_adaptive import paired_intervals, seed_effects
from train_adaptive import architecture, load_head
from train_weather_split import anchor_path
from weather_roll_data import encoded, unpack

DEST = OUT / "split_audit"
POOL = POOLS["owner"]
MODES = ("bank", "slot", "route_slot")
ARMS = (*POOL, "owner_same", "owner_match")


@torch.no_grad()
def validation(net, select):
    gains, risks = [], []
    for ix in torch.arange(len(select[0]),device=DEVICE).split(32):
        z,b,_,y,g = unpack(select,ix,2)
        u = g.columns().double()
        residual = y.double()-b
        a = net(z,g).double()
        risks.append((b.double()+u@a-y).square().mean((1,2)))
        by_col = ((2*(u.mT@residual)-a)*a).sum(-1)/(b.size(1)*b.size(2))
        gains.append((g.masks()*by_col[:,None]).sum(-1))
    return torch.cat(gains).cpu().numpy(),torch.cat(risks).mean().item()


def retrain(bank,root,seed,name,train,select):
    prior = read(root/(name+".json"))
    torch.manual_seed(seed+129)
    net = ExpertBank(**architecture(name,bank)).to(DEVICE)
    assert len(net.heads)==2 and not set(net.heads[0].parameters()) & set(net.heads[1].parameters())
    opts = [torch.optim.AdamW(h.parameters(),lr=.001,weight_decay=.0001) for h in net.heads]
    stream = torch.Generator().manual_seed(seed+9191)
    states, gains, risks = [], [], []
    for ep in range(7):
        if ep:
            net.train()
            for ix in torch.randperm(len(train[0]),generator=stream).to(DEVICE).split(16):
                z,b,target,_,g = unpack(train,ix,2)
                error = (net(z,g)-target).square()
                for slot,(head,opt) in enumerate(zip(net.heads,opts)):
                    opt.zero_grad(set_to_none=True)
                    loss = (error*g.masks()[:,slot,:,None]).sum()/b.numel()
                    torch.autograd.backward(loss,inputs=list(head.parameters()),retain_graph=slot==0)
                for opt in opts:
                    opt.step()
        net.eval()
        gain,risk = validation(net,select)
        gains.append(gain)
        risks.append(risk)
        states.append(copy.deepcopy(net))
    epoch = int(np.argmin(risks))
    assert epoch==prior["epoch"]
    delta = max(abs(r-c["select"]) for r,c in zip(risks,prior["curve"]))
    ref = load_head(root/(name+".pt"),DEVICE)
    weights = max(float((a-b).detach().abs().max()) for a,b in zip(states[epoch].parameters(),ref.parameters()))
    if delta>2e-7 or weights>2e-6:
        raise ValueError((name,delta,weights))
    return states,np.stack(gains),dict(expert=name,epoch=epoch,max_select_delta=delta,max_weight_delta=weights)


def choose(scores,state,old,n_routes):
    # [model,epoch,origin,slot]. On an unseen route use the pooled slot
    # epoch for slot variants and the original private fallback architecture.
    pooled = scores.mean(2).argmax(1)
    decisions = []
    for s in range(n_routes):
        take = state==s
        if not (s<3 or take.any()):
            continue
        mean = scores[:,:,take].mean(2) if take.any() else np.zeros_like(scores[:,:,0])
        for mode in MODES:
            if mode=="bank":
                epochs = np.repeat(np.array(old)[:,None],2,axis=1)
            elif mode=="route_slot" and take.any():
                epochs = mean.argmax(1)
            else:
                epochs = pooled
            best = np.take_along_axis(mean,epochs[:,None,:],axis=1)[:,0,:]
            for arm in ARMS:
                if arm in POOL:
                    types = [POOL.index(arm)]*2
                elif arm=="owner_same":
                    types = [best.sum(1).argmax()]*2
                else:
                    types = best.argmax(0)
                for k,j in enumerate(types):
                    decisions.append(dict(mode=mode,arm=arm,state=s,slot=k,expert=POOL[j],
                                          epoch=int(epochs[j,k]),select_n=int(take.sum()),
                                          select_gain=float(best[j,k]) if take.any() else None))
    return decisions


def train_all(t):
    checks,decisions,curves = [],[],[]
    hashes = {}
    for root in sorted(OUT.glob("2021-*/20??")):
        fold,seed = root.parent.name,int(root.name)
        ident = read(root/"private.json")["inputs"]
        assert sha(anchor_path(seed))==ident["anchor"] and sha(root.parent/"windows.json")==ident["windows"]
        anchor = Model.load(anchor_path(seed)).to(DEVICE).eval()
        train,select = [encoded(t,t.indices(fold,k),anchor) for k in ("fit","select")]
        state = select[-1].cpu().numpy()
        nets,scores,old = {},[],[]
        for name in POOL:
            snapshots,gain,check = retrain(t.bank,root,seed,name,train,select)
            nets.update({(name,i):net for i,net in enumerate(snapshots)})
            scores.append(gain)
            old.append(check["epoch"])
            checks.append(dict(fold=fold,seed=seed,**check))
            for s in [-1,*np.unique(state)]:
                take = state==s if s>=0 else np.ones_like(state,dtype=bool)
                for ep,row in enumerate(gain[:,take].mean(1)):
                    curves.append(dict(fold=fold,seed=seed,expert=name,state=s,epoch=ep,n=int(take.sum()),
                                       gain_0=row[0],gain_1=row[1]))
        rows = choose(np.stack(scores),state,old,len(t.bank.union))
        decisions.extend(dict(fold=fold,seed=seed,**r) for r in rows)
        selected = sorted({(r["expert"],r["epoch"]) for r in rows})
        path = DEST/"epoch_weights"/f"{fold}_{seed}.pt"
        path.parent.mkdir(parents=True,exist_ok=True)
        torch.save({key:{k:v.cpu() for k,v in nets[key].state_dict().items()} for key in selected},path)
        hashes[path.as_posix()] = sha(path)
        del train,select,nets
        print("retrained",fold,seed,flush=True)
    for suffix,rows in [("checks",checks),("decisions",decisions),("curves",curves)]:
        path = DEST/f"epoch_{suffix}.csv"
        pd.DataFrame(rows).to_csv(path,index=False)
        hashes[path.as_posix()] = sha(path)
    write(DEST/"epoch_lock.json",dict(protocol=sha(OUT/"protocol.json"),files=hashes,
          original=sha(OUT/"policy_lock.json"),script=sha(__file__)))


@torch.inference_mode()
def evaluate(t,fold,seed,rows):
    anchor = Model.load(anchor_path(seed)).to(DEVICE).eval()
    weights = torch.load(DEST/"epoch_weights"/f"{fold}_{seed}.pt",map_location="cpu",weights_only=True)
    nets = []
    for (name,_),state in weights.items():
        net = ExpertBank(**architecture(name,t.bank))
        net.load_state_dict(state)
        nets.append(net.to(DEVICE).eval())
    labels = [m+"."+a for m in MODES for a in ARMS]
    table = torch.full((len(t.bank.union),len(labels),2),-1,dtype=torch.long,device=DEVICE)
    for r in rows.itertuples():
        table[r.state,labels.index(r.mode+"."+r.arm),r.slot] = list(weights).index((r.expert,r.epoch))
    data = []
    ids = t.indices(fold,"evaluation")
    for i in range(0,len(ids),32):
        ix = ids[i:i+32]
        x,b,y,g = t.batch(ix)
        z = anchor.encoder(x,b)
        stack = torch.stack([net(z,g) for net in nets],1)
        choice = table[g.state]
        assert (choice>=0).all()
        source = choice.gather(2,g.owner.clamp_min(0)[:,None].expand(-1,len(labels),-1))
        a = stack[torch.arange(len(ix),device=DEVICE)[:,None,None],source,
                  torch.arange(g.owner.size(1),device=DEVICE)].double()
        residual = (y.double()-b)[:,None]-g.columns().double()[:,None]@a
        data.append(pd.DataFrame(dict(fold=fold,seed=seed,origin=np.repeat(t.ticks[ix],len(labels)),
                    arm=np.tile(labels,len(ix)),mse=residual.square().mean((-2,-1)).flatten().cpu().numpy(),
                    mae=residual.abs().mean((-2,-1)).flatten().cpu().numpy())))
    print("scored",fold,seed,flush=True)
    return pd.concat(data,ignore_index=True)


def score(t):
    verify(DEST/"epoch_lock.json")
    decisions = pd.read_csv(DEST/"epoch_decisions.csv")
    df = pd.concat([evaluate(t,f,s,g) for (f,s),g in decisions.groupby(["fold","seed"])],ignore_index=True)
    path = OUT/"origins.csv.gz"
    assert sha(path)==read(OUT/"evaluation.json")["files"][path.name]
    prior = pd.read_csv(path,usecols=["fold","seed","origin","arm","mse","mae"])
    ref = prior[prior.arm.isin(ARMS)].copy()
    ref["arm"] = "bank."+ref.arm
    keys = ["fold","seed","origin","arm"]
    a = df[df.arm.str.startswith("bank.")].set_index(keys).sort_index()
    b = ref.set_index(keys).sort_index()
    assert a.index.equals(b.index)
    err = float((a-b).abs().max().max())
    if err>2e-6:
        raise ValueError(f"Archived score mismatch {err}")
    write(DEST/"epoch_score_check.json",dict(max_abs=err,n=len(a)))
    df.to_csv(DEST/"epoch_origins.csv.gz",index=False,compression=dict(method="gzip",mtime=0,compresslevel=4))


if __name__=="__main__":
    import sys
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    verify(OUT/"training_lock.json")
    verify(OUT/"policy_lock.json")
    timeline = Archive()
    if "--score-only" not in sys.argv:
        train_all(timeline)
    score(timeline)
