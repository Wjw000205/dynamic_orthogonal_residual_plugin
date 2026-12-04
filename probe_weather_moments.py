"""Retrospective low-order moment split inside the locked Weather joint projectors."""
import argparse
import copy
import time

import numpy as np
import pandas as pd
import torch

from adaptive_data import OUT, PLAN
from adaptive_experts import ExpertBank
from adaptive_policy import group_geometry
from audit_split_partitions import ROOT as PART, build, folds, geometry, partition
from component_v06 import atomic_save
from native import sha, write
from oci_net import Geometry
from oci_runtime import Model
from oci_study import DEVICE, read
from replay_adaptive import Archive
from select_adaptive import verify
from summarize_adaptive import paired_intervals, seed_effects
from train_adaptive import load_head
from train_weather_split import anchor_path
from weather_roll_data import encoded, locked

ROOT = OUT/"frequency"
SLOTS = ("level","trend","remainder")
REFS = ("level_tcn","union_tcn","atomic_tcn","base")
NAME = "moments_tcn"
ARGS = dict(kind="tcn_pair",slots=3,width=32,states=5,budget=16000)
RULE = dict(status="Post hoc Weather 2021 July-December. Same observed panel, no independent confirmation.",
            geometry="QR original valid span, then two-pass Gram-Schmidt on projected orthonormal discrete moments, "
                     "constant, centered linear, centered quadratic. Stop at state rank. Reject a degenerate pivot.",
            training="Three private TCN heads, same input and batch order, separate AdamW, 6 epochs, "
                     "common lowest select MSE over 0..6, ties earliest. No gates.",
            args=ARGS,primary="level_tcn MSE minus moments_tcn MSE, paired by origin and averaged across seeds.")


def moment_table(bank):
    old = Geometry(bank.union.cpu().double(),bank.owner.cpu(),bank.slots,torch.arange(len(bank.union)))
    h = old.basis.size(1)
    x = torch.linspace(-1.,1.,h,dtype=torch.float64)
    p = torch.stack((torch.ones_like(x),x,x.square()-x.square().mean()),1)
    p = p/p.norm(dim=0)
    torch.testing.assert_close(p.T@p,torch.eye(3,dtype=p.dtype),atol=1e-14,rtol=0)
    u = torch.zeros(len(old.state),h,3,dtype=p.dtype)
    owner = torch.full((len(old.state),3),-1,dtype=torch.long)
    rows = []
    for s in old.state.tolist():
        valid = old.owner[s]>=0
        rank = int(valid.sum())
        if rank==0:
            continue
        if rank>3:
            raise ValueError("The three moment carriers cannot span this route")
        q = torch.linalg.qr(old.basis[s,:,valid],mode="reduced").Q
        for k in range(rank):
            v = q.T@p[:,k]
            projected = float(v.norm())
            residual = q@v
            for _ in range(2):
                prev = u[s,:,:k]
                residual = residual-prev@(prev.T@residual)
            norm = float(residual.norm())
            if norm<1e-10:
                raise ValueError(f"Degenerate projected moment, route {s}, slot {k}, norm {norm}")
            u[s,:,k] = residual/norm
            owner[s,k] = k
            cos = p.T@u[s,:,k]
            if k and cos[:k].abs().max()>1e-12:
                raise ArithmeticError("Lower-order moment leaked into the remainder")
            rows.append(dict(state=s,rank=rank,slot=SLOTS[k],projection_norm=projected,
                             pivot_norm=norm,cos_level=float(cos[0]),cos_trend=float(cos[1]),
                             cos_quadratic=float(cos[2]),outside_polynomials=float(1-cos.square().sum())))
    g = Geometry(u.float(),owner,3,old.state).validate()
    v = g.columns().double()
    errors = dict(projector=float((v@v.mT-old.columns()@old.columns().mT).abs().max()),
                  orthogonality=float((v.mT@v-torch.diag_embed((owner>=0).double())).abs().max()))
    if max(errors.values())>3e-7 or not torch.equal((owner>=0).sum(1),(old.owner>=0).sum(1)):
        raise ArithmeticError("Geometry changed")
    pd.DataFrame(rows).to_csv(ROOT/"moments_geometry.csv",index=False)
    return (g.basis.to(DEVICE),owner.to(DEVICE)),errors


def geo(table,state):
    return Geometry(table[0][state],table[1][state],3,state)


@torch.no_grad()
def select(net,table,pack):
    out = []
    for ix in torch.arange(len(pack[0]),device=DEVICE).split(32):
        z,b,y,state = [pack[k][ix] for k in (0,1,3,6)]
        g = geo(table,state)
        a = net(z,g).double()
        u = g.columns().double()
        e = y.double()-b
        gain = ((2*(u.mT@e)-a)*a).sum(-1)/(b.size(1)*b.size(2))
        out.append(torch.cat(((e-u@a).square().mean((1,2))[:,None],gain),1))
    return torch.cat(out).mean(0).cpu().tolist()


def fit(t,table,fold,seed):
    path = ROOT/"moments_weights"/fold/f"{seed}.pt"
    receipt = path.with_suffix(".json")
    identity = dict(fold=fold,seed=seed,anchor=sha(anchor_path(seed)),bank=t.identity["bank"],
                    windows=sha(OUT/fold/"windows.json"),protocol=sha(ROOT/"moments_protocol.json"),
                    source=sha(__file__),training_lock=sha(OUT/"training_lock.json"))
    if receipt.exists():
        r = read(receipt)
        if original_training_source(r["inputs"]["source"]):
            identity["source"] = r["inputs"]["source"]
        if r["inputs"]!=identity or r["sha"]!=sha(path):
            raise ValueError(f"Changed receipt or inputs {path}")
        return path,receipt
    path.parent.mkdir(parents=True,exist_ok=True)
    anchor = Model.load(anchor_path(seed)).to(DEVICE).eval()
    train,val = [encoded(t,t.indices(fold,k),anchor) for k in ("fit","select")]
    torch.manual_seed(seed+129)
    net = ExpertBank(**ARGS).to(DEVICE)
    opts = [torch.optim.AdamW(h.parameters(),lr=.001,weight_decay=.0001) for h in net.heads]
    stream = torch.Generator().manual_seed(seed+9191)
    best = np.inf
    curves = []
    start = time.perf_counter()
    for ep in range(7):
        losses = []
        if ep:
            net.train()
            for ix in torch.randperm(len(train[0]),generator=stream).to(DEVICE).split(16):
                z,b,y,state = [train[k][ix] for k in (0,1,3,6)]
                g = geo(table,state)
                target = g.columns().mT@(y-b)
                loss = (net(z,g)-target).square().sum((0,2))/b.numel()
                for opt in opts:
                    opt.zero_grad(set_to_none=True)
                loss.sum().backward()
                for opt in opts:
                    opt.step()
                losses.append(loss.detach())
        mse,*gains = select(net.eval(),table,val)
        if not np.isfinite([mse,*gains]).all():
            raise FloatingPointError((fold,seed,ep))
        curves.append(dict(epoch=ep,fit_slot=torch.stack(losses).mean(0).tolist() if ep else None,
                           select_mse=mse,select_gain=gains))
        if mse<best:
            best,chosen,weights = mse,ep,copy.deepcopy(net.state_dict())
    atomic_save(path,dict(version="weather-moments-1",args=ARGS,state=weights,inputs=identity,
                          basis=table[0].cpu(),owner=table[1].cpu()))
    write(receipt,dict(inputs=identity,sha=sha(path),epoch=chosen,steps=144,params=sum(p.numel() for p in net.parameters()),
                       seconds=time.perf_counter()-start,curve=curves))
    return path,receipt


@torch.inference_mode()
def evaluate(t,table,level,fold,seed):
    anchor = Model.load(anchor_path(seed)).to(DEVICE).eval()
    saved = torch.load(ROOT/"moments_weights"/fold/f"{seed}.pt",map_location="cpu",weights_only=True)
    assert saved["version"]=="weather-moments-1" and saved["inputs"]["anchor"]==sha(anchor_path(seed))
    assert torch.equal(saved["basis"],table[0].cpu()) and torch.equal(saved["owner"],table[1].cpu())
    net = ExpertBank(**saved["args"])
    net.load_state_dict(saved["state"])
    net.to(DEVICE).eval()
    pair = build("level_tcn",seed)
    path = PART/"partitions"/fold/str(seed)/"level_tcn.pt"
    assert sha(path)==read(PART/"partition_lock.json")[path.as_posix()]
    pair.load_state_dict(torch.load(path,map_location=DEVICE,weights_only=True)["pair"])
    pair.eval()
    refs = {k:load_head(OUT/fold/str(seed)/(k+".pt"),DEVICE) for k in ("union_tcn","atomic_tcn")}
    ids = t.indices(fold,"evaluation")
    rows = []
    for i in range(0,len(ids),48):
        ix = ids[i:i+48]
        x,b,y,raw = t.batch(ix)
        z = anchor.encoder(x,b)
        g = geo(table,raw.state)
        u = g.columns().double()
        e = y.double()-b
        target = u.mT@e
        level_g = geometry(level,raw.state)
        preds = {NAME:u@net(z,g).double(),"level_tcn":level_g.columns().double()@pair(z,level_g).double(),
                 "base":torch.zeros_like(e)}
        for k,model in refs.items():
            preds[k] = raw.columns().double()@model(z,group_geometry(raw,k)).double()
        denom = b.size(1)*b.size(2)
        for arm,delta in preds.items():
            a = u.mT@delta
            err = e-delta
            mse = err.square().mean((1,2))
            target_energy = target.square().sum(-1)/denom
            error_energy = (target-a).square().sum(-1)/denom
            gain = target_energy-error_energy
            discrepancy = (e.square().mean((1,2))-mse-gain.sum(-1)).abs()
            reconstruction = (u@a-delta).abs().amax((1,2))
            if discrepancy.max()>2e-5 or reconstruction.max()>2e-5 or not torch.isfinite(mse).all():
                raise ArithmeticError("Failed gain or reconstruction check")
            values = torch.cat([mse[:,None],err.abs().mean((1,2))[:,None],discrepancy[:,None],
                                reconstruction[:,None],target_energy,error_energy,gain],1)
            cols = ["mse","mae","identity_error","reconstruction_error"]+[
                f"{metric}_{k}" for metric in ("target","error","gain") for k in SLOTS]
            rows.append(pd.DataFrame(values.cpu().numpy(),columns=cols).assign(
                fold=fold,seed=seed,arm=arm,state=raw.state.cpu().numpy(),origin=t.ticks[ix]))
    return pd.concat(rows,ignore_index=True)


def summarize(df,errors):
    keys = ["fold","seed","origin","state","arm"]
    scores = ["mse","mae"]
    old = pd.concat([pd.read_csv(path,usecols=keys+scores) for path in
                     (PART/"partition_origins.csv.gz",OUT/"origins.csv.gz")])
    a = df[df.arm.isin(REFS)].set_index(keys)[scores].sort_index()
    b = old[old.arm.isin(REFS)].set_index(keys)[scores].sort_index()
    assert a.index.equals(b.index) and not a.index.duplicated().any()
    np.testing.assert_allclose(a,b,rtol=2e-5,atol=2e-6)
    errors.update(replay_max_abs=float((a-b).abs().max().max()),
                  risk_max_abs=float(df.identity_error.max()),reconstruction_max_abs=float(df.reconstruction_error.max()))
    write(ROOT/"moments_checks.json",errors)
    metrics = scores+[f"{m}_{k}" for m in ("target","error","gain") for k in SLOTS]
    def agg(keys):
        grouped = df.groupby(keys+["arm"])
        return grouped[metrics].mean().assign(n_origins=grouped.origin.nunique()).reset_index()
    monthly,seed,total = agg(["fold","seed"]),agg(["seed"]),agg([])
    for name,frame in [("by_fold_seed",monthly),("by_seed",seed),("summary",total),
                       ("by_state",agg(["state"])),("by_fold_state_seed",agg(["fold","state","seed"]))]:
        frame.to_csv(ROOT/f"moments_{name}.csv",index=False)
    pairs = [(NAME,ref,k) for ref in REFS for k in scores+["error_"+s for s in SLOTS]]
    effects = seed_effects(monthly,seed,pairs)
    # The upstream helper only aggregates the two named loss columns. Reuse
    # the same bootstrap stream for each projected component under an alias.
    frames = []
    for metric in scores+["error_"+s for s in SLOTS]:
        renamed = df[["fold","origin","arm",metric]].rename(columns={metric:"mse"})
        renamed["mae"] = renamed.mse
        sub = effects[effects.metric==metric].assign(metric="mse")
        part,_ = paired_intervals(renamed,[(NAME,ref,"mse") for ref in REFS],sub)
        frames.append(part.assign(metric=metric))
    ci = pd.concat(frames,ignore_index=True)
    ci["primary"] = (ci.reference=="level_tcn") & (ci.metric=="mse")
    effects.to_csv(ROOT/"moments_deltas.csv",index=False)
    ci.to_csv(ROOT/"moments_paired.csv",index=False)
    print(total.to_string(index=False))
    print(ci[(ci.fold=="all") & (ci.reference=="level_tcn")].to_string(index=False))


def original_training_source(digest):
    """Allow the archived pre-reporting-fix hash only for identical training code."""
    import gzip
    import hashlib
    from pathlib import Path
    snapshot = ROOT/"moments_training_source.py.gz"
    if not snapshot.exists():
        return False
    original = gzip.decompress(snapshot.read_bytes())
    marker = b"\ndef summarize("
    current = Path(__file__).read_bytes().partition(marker)[0]
    shim = (b'        if original_training_source(r["inputs"]["source"]):\n'
            b'            identity["source"] = r["inputs"]["source"]\n')
    return (hashlib.sha256(original).hexdigest()==digest and
            current.replace(shim,b"")==original.partition(marker)[0])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summarize",action="store_true")
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Checks require assertions")
    verify(OUT/"training_lock.json")
    verify(OUT/"policy_lock.json")
    ROOT.mkdir(parents=True,exist_ok=True)
    locked(ROOT/"moments_protocol.json",RULE)
    t = Archive()
    table,errors = moment_table(t.bank)
    level = partition(t.bank,"level_tcn")
    panel = ROOT/"moments_origins.csv.gz"
    if args.summarize:
        summarize(pd.read_csv(panel),errors)
        return
    files = {}
    for fold in folds():
        for seed in PLAN["seeds"]:
            for path in fit(t,table,fold,seed):
                files[path.as_posix()] = sha(path)
            print("trained",fold,seed,flush=True)
    lock = ROOT/"moments_lock.json"
    locked(lock,dict(protocol=sha(ROOT/"moments_protocol.json"),files=files,
                     reference_lock=sha(PART/"partition_lock.json"),geometry=sha(ROOT/"moments_geometry.csv")))
    frames = []
    for fold in folds():
        for seed in PLAN["seeds"]:
            frames.append(evaluate(t,table,level,fold,seed))
            print("scored",fold,seed,flush=True)
    df = pd.concat(frames,ignore_index=True)
    df.to_csv(panel,index=False,compression=dict(method="gzip",mtime=0,compresslevel=4))
    summarize(df,errors)


if __name__=="__main__":
    main()
