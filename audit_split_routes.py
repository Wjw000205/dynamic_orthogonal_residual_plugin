"""Post hoc Weather diagnostic with disjoint route x owner-slot parameters."""
import argparse
import copy

import numpy as np
import pandas as pd
import torch

from adaptive_data import OUT
from adaptive_experts import ExpertBank
from audit_split_epochs import DEST, POOL, ARMS, validation
from native import sha, write
from oci_net import Geometry
from oci_runtime import Model
from oci_study import DEVICE, read
from replay_adaptive import Archive
from select_adaptive import verify
from train_adaptive import architecture
from train_weather_split import anchor_path
from weather_roll_data import encoded, unpack


def filtered_order(n,route,seed):
    """Retain original epoch boundaries and relative order within each batch."""
    generator = torch.Generator().manual_seed(seed+9191)
    return [[filtered.to(DEVICE) for ix in torch.randperm(n,generator=generator).split(16)
             if len(filtered:=ix[route[ix]])] for _ in range(6)]


def train_route(bank,seed,name,train,select,order):
    torch.manual_seed(seed+129)
    net = ExpertBank(**architecture(name,bank)).to(DEVICE)
    opts = [torch.optim.AdamW(h.parameters(),lr=.001,weight_decay=.0001) for h in net.heads]
    snapshots,curves = [],[]
    for ep in range(7):
        if ep:
            net.train()
            for ix in order[ep-1]:
                z,b,target,_,g = unpack(train,ix,bank.slots)
                assert g.state.unique().numel()==1
                error = (net(z,g)-target).square()
                for k,(head,opt) in enumerate(zip(net.heads,opts)):
                    opt.zero_grad(set_to_none=True)
                    loss = (error*g.masks()[:,k,:,None]).sum()/b.numel()
                    torch.autograd.backward(loss,inputs=list(head.parameters()),retain_graph=k==0)
                for opt in opts:
                    opt.step()
        net.eval()
        curves.append(validation(net,select)[0].mean(0) if len(select[0]) else np.zeros(bank.slots))
        snapshots.append(copy.deepcopy(net))
    curves = np.stack(curves)
    selected = curves.argmax(0)
    for k,ep in enumerate(selected):
        net.heads[k].load_state_dict(snapshots[ep].heads[k].state_dict())
    return net.cpu().state_dict(),curves,selected


def train_all(t):
    records,curves,choices,files = [],[],[],{}
    for root in sorted(OUT.glob("2021-*/20??")):
        fold,seed = root.parent.name,int(root.name)
        ident = read(root/"private.json")["inputs"]
        assert sha(anchor_path(seed))==ident["anchor"] and sha(root.parent/"windows.json")==ident["windows"]
        anchor = Model.load(anchor_path(seed)).to(DEVICE).eval()
        train,val = [encoded(t,t.indices(fold,k),anchor) for k in ("fit","select")]
        states = {}
        for s,owners in enumerate(t.bank.owner.cpu()):
            if (owners<0).all():
                continue
            fit_mask = train[-1].cpu()==s
            n_fit = int(fit_mask.sum())
            select = tuple(v[val[-1]==s] for v in val)
            n_select = len(select[0])
            order = filtered_order(len(fit_mask),fit_mask,seed)
            assert all(sum(map(len,epoch))==n_fit for epoch in order)
            info = dict(fold=fold,seed=seed,state=s,fit_n=n_fit,select_n=n_select,supported=bool(n_fit and n_select))
            scores = np.zeros((len(POOL),2))
            epochs = np.zeros_like(scores,dtype=int)
            for j,name in enumerate(POOL):
                args = architecture(name,t.bank)
                count = sum(p.numel() for p in ExpertBank(**args).parameters())
                records.append(dict(**info,expert=name,trained_params=count if n_fit else 0,
                                    steps_per_head=sum(map(len,order)),samples_per_head=6*n_fit))
                if not n_fit:
                    continue
                weights,curve,selected = train_route(t.bank,seed,name,train,select,order)
                states[s,name] = weights
                scores[j] = curve.max(0)
                epochs[j] = selected
                for ep,v in enumerate(curve):
                    curves.append(dict(**info,expert=name,epoch=ep,gain_0=v[0] if n_select else None,
                                       gain_1=v[1] if n_select else None))
            for arm in ARMS:
                if arm in POOL:
                    kinds = [POOL.index(arm)]*2
                elif arm=="owner_same":
                    kinds = [scores.sum(1).argmax()]*2
                else:
                    kinds = scores.argmax(0)
                for k,j in enumerate(kinds):
                    choices.append(dict(**info,arm=arm,slot=k,expert=POOL[j] if info["supported"] else "off",
                                        epoch=int(epochs[j,k]),select_gain=scores[j,k] if info["supported"] else None))
        path = DEST/"routes_weights"/f"{fold}_{seed}.pt"
        path.parent.mkdir(parents=True,exist_ok=True)
        torch.save(states,path)
        files[path.as_posix()] = sha(path)
        del train,val
        print("route training",fold,seed,flush=True)
    for key,rows in [("costs",records),("curves",curves),("decisions",choices)]:
        path = DEST/f"routes_{key}.csv"
        pd.DataFrame(rows).to_csv(path,index=False)
        files[path.as_posix()] = sha(path)
    write(DEST/"routes_lock.json",dict(protocol=sha(OUT/"protocol.json"),files=files,
          previous=sha(DEST/"epoch_lock.json"),script=sha(__file__)))


@torch.inference_mode()
def evaluate(t,fold,seed,choices):
    anchor = Model.load(anchor_path(seed)).to(DEVICE).eval()
    weights = torch.load(DEST/"routes_weights"/f"{fold}_{seed}.pt",map_location="cpu",weights_only=True)
    nets = {}
    for (s,name),state in weights.items():
        net = ExpertBank(**architecture(name,t.bank))
        net.load_state_dict(state)
        nets[s,name] = net.to(DEVICE).eval()
    ids = t.indices(fold,"evaluation")
    rows = []
    for s,group in choices.groupby("state"):
        supported = bool(group.supported.iloc[0])
        selections = group.pivot(index="arm",columns="slot",values="expert").loc[list(ARMS)]
        if supported:
            sources = torch.tensor([[POOL.index(v) for v in row] for row in selections.values],device=DEVICE)
        # The original geometry and routing are independent of the training seed.
        # Route masks are computed on legal inputs only.
        for i in range(0,len(ids),32):
            ix = ids[i:i+32]
            x,b,y,g = t.batch(ix)
            mask = g.state==s
            if not mask.any():
                continue
            ix = ix[mask.cpu().numpy()]
            g = Geometry(g.basis[mask],g.owner[mask],g.slots,g.state[mask])
            b,y = b[mask],y[mask]
            residual = (y.double()-b)[:,None].expand(-1,len(ARMS),-1,-1)
            if supported:
                z = anchor.encoder(x[mask],b)
                stack = torch.stack([nets[s,k](z,g) for k in POOL],1)
                source = sources[:,g.owner[0].clamp_min(0)]
                a = stack[torch.arange(len(ix),device=DEVICE)[:,None,None],source,
                          torch.arange(g.owner.size(1),device=DEVICE)].double()
                residual = residual-g.columns().double()[:,None]@a
            rows.append(pd.DataFrame(dict(fold=fold,seed=seed,state=s,supported=supported,
                        origin=np.repeat(t.ticks[ix],len(ARMS)),arm=np.tile(ARMS,len(ix)),
                        mse=residual.square().mean((-2,-1)).flatten().cpu().numpy(),
                        mae=residual.abs().mean((-2,-1)).flatten().cpu().numpy())))
    print("route scores",fold,seed,flush=True)
    return pd.concat(rows,ignore_index=True)


def score(t):
    verify(DEST/"routes_lock.json")
    decisions = pd.read_csv(DEST/"routes_decisions.csv")
    df = pd.concat([evaluate(t,f,s,g) for (f,s),g in decisions.groupby(["fold","seed"])],ignore_index=True)
    key = ["fold","seed","origin"]
    assert len(df)==24927*3*len(ARMS) and not df.duplicated(key+["arm"]).any()
    path = OUT/"origins.csv.gz"
    assert sha(path)==read(OUT/"evaluation.json")["files"][path.name]
    base = pd.read_csv(path,usecols=key+["arm","mse","mae","state"])
    base = base[base.arm=="base"].rename(columns=dict(mse="base_mse",mae="base_mae")).drop(columns="arm")
    df = df.merge(base,on=key+["state"],validate="many_to_one")
    pooled = pd.read_csv(DEST/"epoch_origins.csv.gz")
    pooled = pooled[pooled.arm.str.startswith("route_slot.")].copy()
    pooled.arm = pooled.arm.str.split(".").str[-1]
    df = df.merge(pooled.rename(columns=dict(mse="pooled_mse",mae="pooled_mae")),
                  on=key+["arm"],validate="one_to_one")
    assert len(df)==24927*3*len(ARMS)
    off = ~df.supported
    for metric in ("mse","mae"):
        np.testing.assert_allclose(df.loc[off,metric],df.loc[off,"base_"+metric],rtol=0,atol=1e-12)
        df.loc[off,metric] = df.loc[off,"base_"+metric]
        df.loc[off,"pooled_"+metric] = df.loc[off,"base_"+metric]
    df.to_csv(DEST/"routes_origins.csv.gz",index=False,compression=dict(method="gzip",mtime=0,compresslevel=4))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--score-only",action="store_true")
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Checks require assertions")
    verify(OUT/"training_lock.json")
    verify(OUT/"policy_lock.json")
    verify(DEST/"epoch_lock.json")
    timeline = Archive()
    if not args.score_only:
        train_all(timeline)
    score(timeline)
