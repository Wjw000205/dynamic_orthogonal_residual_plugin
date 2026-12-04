"""Retrospective controlled repartitions. Never overwrite the original Weather panel."""
import copy
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from adaptive_data import OUT, PLAN
from adaptive_experts import ExpertBank
from component_v06 import atomic_save
from native import sha, write
from oci_net import Geometry
from oci_runtime import Model
from oci_study import DEVICE, read
from replay_adaptive import Archive
from select_adaptive import verify
from summarize_adaptive import paired_intervals, seed_effects
from train_weather_split import anchor_path
from weather_roll_data import encoded, locked

ROOT = OUT/"split_audit"
ARMS = ("original","wide","rebind","rotate","level_rank","level","level_linear","level_tcn")
FAMILIES = ("level","level_linear","level_tcn")
METRICS = ["mse","mae"]


def partition(bank, arm):
    """Return a bank with the same joint projector. Only in-span group assignments change."""
    u = bank.union.detach().cpu().double().clone()
    owner = bank.owner.cpu().clone()
    for state in range(len(u)):
        valid = owner[state]>=0
        if not valid.any():
            continue
        q = u[state,:,valid]
        ids = owner[state,valid]
        if arm=="rebind" and state==2:
            owner[state,valid] = 1-ids
        elif arm=="rotate":
            i,j = [int(torch.where(ids==slot)[0][0]) for slot in (0,1)]
            a,b = q[:,i],q[:,j]
            u[state,:,i],u[state,:,j] = (a+b)/2**.5,(b-a)/2**.5
        elif arm.startswith("level"):
            # QR completion gives the zero-mean part inside span(U).
            level = q.sum(0)[:,None]
            if level.norm()<1e-10:
                raise ValueError("No level direction in this state")
            v = q@torch.linalg.qr(level,mode="complete").Q
            assert v[:,1:].mean(0).abs().max()<1e-12
            level_slot = 0 if arm=="level_rank" and (ids==1).sum()>1 else 1
            owner[state,valid] = 1-level_slot
            owner[state,0] = level_slot
            u[state,:,valid] = v
    g = Geometry(u.float(),owner,2,torch.arange(len(owner))).validate()
    before = Geometry(bank.union.cpu(),bank.owner.cpu(),2,g.state)
    torch.testing.assert_close(g.columns()@g.columns().mT,before.columns()@before.columns().mT,atol=3e-7,rtol=0)
    assert torch.equal(g.masks().sum(-1).sort().values,before.masks().sum(-1).sort().values)
    return g.basis.to(DEVICE),g.owner.to(DEVICE)


def geometry(table,state):
    return Geometry(table[0][state],table[1][state],2,state)


def build(arm,seed):
    torch.manual_seed(seed+129)
    kind = {"level_linear":"linear_pair","level_tcn":"tcn_pair"}.get(arm,"private")
    return ExpertBank(kind,2,budget=32000 if arm=="wide" else 16000).to(DEVICE)


def gain(a,b,y,g):
    target = g.columns().double().mT@(y.double()-b)
    col = ((2*target-a)*a).sum(-1)/(b.size(1)*b.size(2))
    return (g.masks().double()@col[:,:,None]).squeeze(-1)


@torch.no_grad()
def select(net,table,pack):
    values = []
    for ix in torch.arange(len(pack[0]),device=DEVICE).split(32):
        z,b,y,state = [pack[k][ix] for k in (0,1,3,6)]
        g = geometry(table,state)
        a = net(z,g).double()
        mse = (b.double()+g.columns().double()@a-y).square().mean((1,2))
        values.append(torch.cat((mse[:,None],gain(a,b,y,g)),1))
    return torch.cat(values).cpu().numpy()


def fit_one(root,arm,seed,table,train,val,identity):
    path = root/(arm+".pt")
    receipt = path.with_suffix(".json")
    if receipt.exists():
        r = read(receipt)
        assert r["inputs"]==identity and sha(path)==r["sha"]
        return
    net = build(arm,seed)
    # Each optimizer only sees its own slot. Disjoint gradients, no shared trainable state.
    opts = [torch.optim.AdamW(h.parameters(),lr=.001,weight_decay=.0001) for h in net.heads]
    stream = torch.Generator().manual_seed(seed+9191)
    states,curves,values = [],[],[]
    for epoch in range(7):
        losses = []
        if epoch:
            net.train()
            for ix in torch.randperm(len(train[0]),generator=stream).to(DEVICE).split(16):
                z,b,y,state = [train[k][ix] for k in (0,1,3,6)]
                g = geometry(table,state)
                target = g.columns().mT@(y-b)
                sq = (net(z,g)-target).square().sum(-1)
                per_slot = (g.masks()*sq[:,None]).sum((0,2))/b.numel()
                for opt in opts:
                    opt.zero_grad(set_to_none=True)
                per_slot.sum().backward()
                for opt in opts:
                    opt.step()
                losses.append(per_slot.detach())
        states.append(copy.deepcopy(net.state_dict()))
        val_scores = select(net.eval(),table,val)
        values.append(val_scores)
        curves.append(dict(epoch=epoch,fit=torch.stack(losses).mean(0).tolist() if losses else None,
                           select=val_scores[:,0].mean(),slot_gain=val_scores[:,1:].mean(0).tolist()))
    mean = np.stack(values).mean(1)
    assert np.isfinite(mean).all()
    ep = int(mean[:,0].argmin())
    slots = mean[:,1:].argmax(0).tolist()
    separate = {k:states[slots[int(k.split(".")[1])]][k] for k in states[0]}
    scores = values[ep][:,1:]
    routes = val[-1].cpu().numpy()
    route_gains = {str(s):scores[routes==s].mean(0).tolist() for s in np.unique(routes)}
    if arm=="original":
        old = OUT/identity["fold"]/str(seed)/"private.pt"
        ref = torch.load(old,map_location=DEVICE,weights_only=True)["state"]
        assert read(old.with_suffix(".json"))["epoch"]==ep
        for k in ref:
            torch.testing.assert_close(states[ep][k],ref[k],atol=0,rtol=0)
    atomic_save(path,dict(pair=states[ep],separate=separate))
    write(receipt,dict(inputs=identity,sha=sha(path),arm=arm,params=sum(p.numel() for p in net.parameters()),
                       pair_epoch=ep,slot_epochs=slots,select_gain=route_gains,curve=curves))


def assignments(root,nstates):
    scores = [read(root/(name+".json"))["select_gain"] for name in FAMILIES]
    same,match = [],[]
    for s in range(nstates):
        v = np.array([r.get(str(s),[0.,0.]) for r in scores])
        same.append([int(v.sum(1).argmax())]*2)
        match.append(v.argmax(0).tolist())
    return dict(level_same=same,level_match=match)


def folds():
    for path in sorted(OUT.glob("2021-*/windows.json")):
        yield path.parent.name


def train(t,tables):
    files = {}
    for fold in folds():
        for seed in PLAN["seeds"]:
            root = ROOT/"partitions"/fold/str(seed)
            root.mkdir(parents=True,exist_ok=True)
            anchor = Model.load(anchor_path(seed)).to(DEVICE)
            train,val = [encoded(t,t.indices(fold,key),anchor) for key in ("fit","select")]
            identity = dict(fold=fold,seed=seed,source=sha("audit_split_partitions.py"),
                            parent=sha(OUT/"policy_lock.json"),bank=t.identity["bank"],
                            anchor=sha(anchor_path(seed)),windows=sha(OUT/fold/"windows.json"),
                            protocol=sha(ROOT/"partition_protocol.json"))
            for arm in ARMS:
                fit_one(root,arm,seed,tables[arm],train,val,identity)
            locked(root/"assignment.json",assignments(root,len(t.bank.union)))
            for p in root.iterdir():
                files[p.as_posix()] = sha(p)
            del train,val
            print(fold,seed,"fitted",flush=True)
    locked(ROOT/"partition_lock.json",files)


@torch.inference_mode()
def score(t,tables,fold,seed):
    root = ROOT/"partitions"/fold/str(seed)
    anchor = Model.load(anchor_path(seed)).to(DEVICE)
    nets = {}
    for arm in ARMS:
        saved = torch.load(root/(arm+".pt"),map_location=DEVICE,weights_only=True)
        for kind in ("pair","separate"):
            net = build(arm,seed)
            net.load_state_dict(saved[kind])
            nets[arm,kind] = net.eval()
    plans = {k:torch.tensor(v,device=DEVICE) for k,v in read(root/"assignment.json").items()}
    rows = []
    ids = t.indices(fold,"evaluation")
    for i in range(0,len(ids),48):
        ix = ids[i:i+48]
        x,b,y,g = t.batch(ix)
        z = anchor.encoder(x,b)
        outputs = {}
        for (arm,kind),net in nets.items():
            geo = geometry(tables[arm],g.state)
            name = arm if kind=="pair" else arm+"_separate"
            outputs[name] = geo,net(z,geo).double()
        geo = outputs["level"][0]
        candidates = torch.stack([outputs[k][1] for k in FAMILIES],1)
        for name,choices in plans.items():
            idx = choices[g.state].gather(1,geo.owner.clamp_min(0))
            chosen = candidates.gather(1,idx[:,None,:,None].expand(-1,1,-1,b.size(2))).squeeze(1)
            outputs[name] = geo,chosen
        metrics = []
        for geo,a in outputs.values():
            err = b.double()+geo.columns().double()@a-y
            gains = gain(a,b,y,geo)
            mse = err.square().mean((1,2))
            discrepancy = (y.double()-b).square().mean((1,2))-mse-gains.sum(1)
            assert discrepancy.abs().max()<2e-5
            metrics.append(torch.stack((mse,err.abs().mean((1,2)),*gains.unbind(1)),1))
        data = torch.stack(metrics,1).cpu().numpy().reshape(-1,4)
        frame = pd.DataFrame(data,columns=METRICS+["gain0","gain1"])
        frame["arm"] = np.tile(list(outputs),len(ix))
        frame["origin"] = np.repeat(t.ticks[ix],len(outputs))
        frame["state"] = np.repeat(g.state.cpu().numpy(),len(outputs))
        rows.append(frame)
    return pd.concat(rows,ignore_index=True).assign(fold=fold,seed=seed)


def summarize(new):
    old = pd.read_csv(OUT/"origins.csv.gz")
    keys = ["fold","seed","origin","state"]
    def sorted_scores(df,name):
        return df[df.arm==name].set_index(keys)[METRICS].sort_index()
    pd.testing.assert_frame_equal(sorted_scores(new,"original"),sorted_scores(old,"private"),rtol=2e-5,atol=2e-6)
    keep = ["base","shared","union","union_tcn","owner_same","owner_match","private","tcn_pair","linear_pair"]
    df = pd.concat([new,old[old.arm.isin(keep)]],ignore_index=True)
    def agg(keys):
        return df.groupby(keys+["arm"]).agg(mse=("mse","mean"),mae=("mae","mean"),
                                           n_origins=("origin","nunique")).reset_index()
    monthly,seed = agg(["fold","seed"]),agg(["seed"])
    for name,frame in [("monthly",monthly),("by_seed",seed),("summary",agg([]))]:
        frame.to_csv(ROOT/f"partition_{name}.csv",index=False)
    new.groupby(["fold","seed","state","arm"])[METRICS+["gain0","gain1"]].mean().to_csv(ROOT/"partition_groups.csv")
    pairs = [(a,"original") for a in ARMS if a!="original"] + [
        ("original_separate","original"),("wide","shared"),("level","level_rank"),
        ("level","union"),("level_match","level_same"),("level_match","owner_match"),
        ("level_same","owner_same"),("level_tcn","tcn_pair"),("level_linear","linear_pair"),
        ("level_separate","original_separate"),("level_match","union_tcn"),
        ("level_tcn","union_tcn"),("level_tcn","base"),("level_same","union_tcn"),
        ("level_tcn","level_same"),("rebind","shared"),("rotate","rebind")]
    contrasts = [(a,b,m) for a,b in pairs for m in METRICS]
    effects = seed_effects(monthly,seed,contrasts)
    ci,_ = paired_intervals(df,contrasts,effects)
    ci.to_csv(ROOT/"partition_pairs.csv",index=False)
    effects.to_csv(ROOT/"partition_deltas.csv",index=False)


def main():
    import gzip
    import hashlib
    verify(OUT/"training_lock.json")
    verify(OUT/"policy_lock.json")
    t = Archive()
    tables = {arm:partition(t.bank,arm) for arm in ARMS}
    lock = ROOT/"partition_lock.json"
    if not lock.exists():
        train(t,tables)
    for path,digest in read(lock).items():
        if sha(path)!=digest:
            raise ValueError(f"Changed partition checkpoint or selection {path}")
    # Original run saved its full source hash. Only downstream reporting changed.
    current = Path(__file__).read_bytes()
    allowed = {sha(__file__)}
    snapshot = ROOT/"partition_training_source.py.gz"
    if snapshot.exists():
        original = gzip.decompress(snapshot.read_bytes())
        marker = b"\ndef summarize("
        if current.partition(marker)[0]==original.partition(marker)[0]:
            allowed.add(hashlib.sha256(original).hexdigest())
    for receipt in (ROOT/"partitions").glob("*/*/original.json"):
        inputs = read(receipt)["inputs"]
        if inputs["source"] not in allowed:
            raise ValueError("Changed training code")
        if (inputs["protocol"]!=sha(ROOT/"partition_protocol.json") or
                inputs["windows"]!=sha(OUT/inputs["fold"]/"windows.json") or
                inputs["anchor"]!=sha(anchor_path(inputs["seed"])) or
                inputs["parent"]!=sha(OUT/"policy_lock.json")):
            raise ValueError("Changed partition inputs")
    panel = pd.concat([score(t,tables,f,s) for f in folds() for s in PLAN["seeds"]],ignore_index=True)
    panel.to_csv(ROOT/"partition_origins.csv.gz",index=False,compression=dict(method="gzip",mtime=0,compresslevel=4))
    summarize(panel)


if __name__=="__main__":
    main()
