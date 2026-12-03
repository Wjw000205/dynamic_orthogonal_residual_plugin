"""Stage 1-4 on verified, read-only native forecast caches."""
import argparse
import copy
import csv
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, ConcatDataset
from threadpoolctl import threadpool_limits

from cache import Windows
from geometry import Moments, solve, descriptors
from native import write, sha
from settings import Config, legacy_exact
from plugin import Plugin, Direct, context, evaluate_explanation

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
def batches(ds,shuffle=False,cfg=None):
    cfg=cfg or legacy_exact()
    for x,b,y,o in DataLoader(ds,batch_size=cfg.batch_size,shuffle=shuffle):
        yield x.to(DEVICE),b.to(DEVICE),y.to(DEVICE),o


def fit(net,ds,sel,idx,seed,cfg=None,history=None):
    cfg=cfg or getattr(net,'cfg',legacy_exact(seed))
    torch.manual_seed(seed)
    opt = torch.optim.AdamW(net.parameters(),lr=cfg.lr,weight_decay=cfg.weight_decay)
    best,wait,trace = np.inf,0,[]
    for epoch in range(cfg.epochs):
        net.train()
        train_sum=0.
        for x,b,y,_ in batches(ds,True,cfg):
            loss = (net(x,b,idx)-(y-b)[:,None]).square().mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            train_sum+=loss.item()*len(x)
        net.eval()
        with torch.no_grad():
            score = sum((net(x,b,idx)-(y-b)[:,None]).square().mean().item()*len(x) for x,b,y,_ in batches(sel,cfg=cfg))/len(sel)
        trace.append(score)
        if history is not None:
            history.append(dict(epoch=epoch+1,train=train_sum/len(ds),validation=score))
        if score<best:
            best,wait,state = score,0,copy.deepcopy(net.state_dict())
        else:
            wait+=1
            if wait>=cfg.patience:
                break
    net.load_state_dict(state)
    return trace


def synchronize():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def count(net):
    return sum(v.numel() for v in net.parameters())


@torch.no_grad()
def calibrate(p, ds, rng=None, full=False, cfg=None):
    cfg=cfg or p.cfg
    if cfg!=p.cfg:
        raise ValueError("configuration mismatch")
    if p.experts.training:
        raise ValueError("freeze candidate in eval mode before calibration")
    h = p.h
    moments = [Moments(h,full=full,cfg=cfg) for _ in range(cfg.prototypes+1)]
    evidence=hashlib.sha256()
    for x,b,y,origins in batches(ds,cfg=cfg):
        for t in (origins,x,b,y):
            evidence.update(t.detach().cpu().contiguous().numpy().tobytes())
        j,_,ood = p.route(x,b)
        ids = (j.masked_fill(ood,0) if cfg.filter_geometry_ood else j).cpu().numpy()
        r = (y-b).cpu().numpy()
        m = p.experts(x,b,p.indices).cpu().numpy()
        moments[0].add(r,m)
        for i in range(1,cfg.prototypes+1):
            moments[i].add(r[ids==i],m[ids==i])
    return install_geometry(p,moments,cfg,discovery_id=evidence.hexdigest())


def estimate(local, global_m, cfg):
    if not local.n or (local is not global_m and local.n<cfg.min_support):
        return global_m.ops/global_m.n,0.
    omega=local.n/(local.n+cfg.pseudocount) if local is not global_m else 1.
    return omega*local.ops/local.n+(1-omega)*global_m.ops/global_m.n,omega


def install_geometry(p,moments,cfg,block_counts=None,epsilon=None,discovery_id=None):
    """Construct every dependent artifact before publishing a new calibration snapshot."""
    if p.cfg!=cfg or len(moments)!=cfg.prototypes+1 or not moments[0].n:
        raise ValueError("incompatible or empty calibration")
    rng=np.random.default_rng(cfg.seed if cfg.random_control_stream=='legacy' else np.random.SeedSequence([cfg.seed,271]))
    support=torch.zeros_like(p.support)
    mask=torch.zeros_like(p.mask)
    frame=torch.zeros_like(p.q)
    global_m = moments[0]
    base_tau = cfg.penalty*max(global_m.energy/global_m.n,1e-12)
    banks = {key:torch.zeros_like(p.q) for key in ["random_orth","residual_pca","single_local","single_long","single_cross"]}
    ridge = p.q.new_zeros(cfg.prototypes+1,3)
    diagnostics = {}
    for i,m in enumerate(moments):
        support[i] = m.n
        if i and m.n<cfg.min_support:
            diagnostics[i] = dict(support=m.n,fallback="global")
            continue
        ops,omega=estimate(m,global_m,cfg)
        tau=base_tau+(epsilon[i] if epsilon is not None else 0.)
        blocks,info=solve(ops,tau,cfg=cfg)
        widths = [v.shape[1] for v in blocks]
        space = np.column_stack(blocks)
        noise = np.linalg.qr(rng.normal(size=(space.shape[0],space.shape[1])))[0]
        eig,axes = np.linalg.eigh(omega*m.pca/m.n+(1-omega)*global_m.pca/global_m.n)
        pc = axes[:,::-1][:,:space.shape[1]]
        # Assign each PCA direction to the candidate with greatest calibration gain.
        pc_groups = [[] for _ in range(3)]
        for u in pc.T:
            pc_groups[np.argmax([u@op@u for op in ops])].append(u)
        offset = 0
        for k,(q,r) in enumerate(zip(blocks,widths)):
            frame[i,k,:,:r] = torch.from_numpy(m.D@q)
            mask[i,k,:r] = True
            banks["random_orth"][i,k,:,:r] = torch.from_numpy(m.D@noise[:,offset:offset+r])
            offset += r
            if pc_groups[k]:
                banks["residual_pca"][i,k,:,:len(pc_groups[k])] = torch.from_numpy(m.D@np.array(pc_groups[k]).T)
            single,_ = solve(ops[k:k+1],tau,cfg=cfg)
            banks[["single_local","single_long","single_cross"][k]][i,k,:,:single[0].shape[1]] = torch.from_numpy(m.D@single[0])
        w,lam = m.ridge()
        ridge[i] = torch.from_numpy(w)
        info.update(support=m.n,omega=omega,threshold=tau,ranks=widths,empirical_spectrum=np.linalg.eigvalsh(m.ops/m.n).tolist(),
                    empirical_gain=sum(float(np.sum(q*((op/m.n)@q))) for q,op in zip(blocks,m.ops)),
                    band_descriptors=[descriptors(m.D@v) for v in blocks],
                    orth_error=float(np.linalg.norm(space.T@space-np.eye(space.shape[1]))),
                    unexplained_dictionary_energy=m.outside/m.n,ridge=w.tolist(),ridge_lambda=lam)
        diagnostics[i] = info
    banks["dynamic_orth"] = frame
    active = [i for i in range(1,cfg.prototypes+1) if moments[i].n>=cfg.min_support]
    perm = list(range(cfg.prototypes+1))
    for a,b in zip(active,active[1:]+active[:1]):
        perm[a]=b
    banks["shuffled_context"] = frame[perm]
    banks["expert_assignment_swap"] = frame[:,[2,0,1]]
    banks["global_orth"] = frame[:1].expand_as(frame)
    if not all(torch.isfinite(a).all() for a in [ridge,*banks.values()]):
        raise FloatingPointError("nonfinite geometry")
    if block_counts is not None:
        counts=np.asarray(block_counts)
        if counts.shape!=(len(moments),) or counts.dtype.kind not in "iu" or (counts<0).any():
            raise ValueError("invalid per-frame block support")
    buffers=dict(p._buffers,q=frame,mask=mask,support=support,enabled=torch.zeros_like(p.enabled),
                 block_support=torch.as_tensor(block_counts,device=frame.device) if block_counts is not None else torch.zeros_like(support))
    metadata=dict(p.meta,geometry_version=hashlib.sha256(frame.cpu().numpy().tobytes()).hexdigest(),
                  geometry_diagnostics=diagnostics)
    calibration=dict(banks={k:v.detach().cpu() for k,v in banks.items()},ridge=ridge.cpu())
    discovery=discovery_id or hashlib.sha256(b"".join(m.ops.tobytes()+str(m.n).encode() for m in moments)).hexdigest()
    p.__dict__.update(_buffers=buffers,meta=metadata,calibration=calibration,discovery=discovery,
                      selection=None,frame_policy="routed",stage="GEOMETRY_READY_UNSELECTED")
    return banks,ridge,diagnostics


def sync_time(fn,repeats=15):
    for _ in range(3):
        fn()
    synchronize()
    start = time.perf_counter()
    for _ in range(repeats):
        fn()
    synchronize()
    return (time.perf_counter()-start)/repeats


@torch.no_grad()
def evaluate(p,direct,banks,ridge,ds,gates=None):
    acc,detail = {},[]
    for x,b,y,origin in batches(ds):
        out = p(x,b)
        j,m = out["state_id"],out["candidate_predictions"]
        residual = (y-b).double()
        variants = {"base_only":torch.zeros_like(b),"direct_residual":direct(x,b,p.indices)[:,0],
                    "candidate_ensemble":torch.einsum("k,bkhc->bhc",ridge[0],m),
                    "contextual_ensemble":torch.einsum("bk,bkhc->bhc",ridge[j],m)}
        ranks = {}
        errors = {}
        for key,bank in banks.items():
            q = bank[j]
            v = q@(q.transpose(-1,-2)@m)
            variants[key] = v.sum(1)
            ranks[key] = q.square().sum((1,2,3))
            gains = (2*residual[:,None]*v-v.double().square()).mean((2,3))
            errors[key] = (residual.square().mean((1,2))-(y-(b+v.sum(1))).double().square().mean((1,2))-gains.sum(1)).abs()
            if key=="dynamic_orth" and gates is not None:
                for o,state,g in zip(origin.tolist(),j.tolist(),gains.tolist()):
                    detail.append([o,state,*g])
        for key,delta in variants.items():
            for mode in (["raw","gated"] if gates is not None else ["raw"]):
                active = mode=="raw" or gates[key]
                err = ((b+delta if active else b)-y).double()
                values = [err.square().mean((1,2)).sum().item(),err.abs().mean((1,2)).sum().item(),
                          (ranks[key].sum().item() if active and key in ranks else 0), int((j==0).sum())]
                entry = acc.setdefault((key,mode),np.zeros(5))
                entry[:4]+=values
                if key in errors and active:
                    entry[4]=max(entry[4],errors[key].max().item())
    return acc,detail



if __name__=="__main__":
    from study_v02 import main
    main()
