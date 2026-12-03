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
from plugin import Plugin, Direct, context, evaluate_explanation

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CFG = dict(mode="offline",seed=2027,hidden_dim=32,dropout=.1,local_length=96,kernel=3,dilations=[1,2,4],
           bins=16,aggregation="deepsets_mean",prototypes=4,min_support=64,ood_quantile=.99,rank_cap=8,
           pseudocount=128,penalty=.001,refine_steps=20,full_horizon=192,dct_dim=64,geometry_dtype="float64",
           lr=.001,weight_decay=.0001,batch_size=64,epochs=20,patience=5,joint_finetune=False,
           case_rule="first target at minimum, lower median and maximum raw per-origin gain; stable origin tie break",
           shuffled_context="fixed cyclic permutation among locally supported states (fallback preserved)",
           perturbation="history + 0.001*sin(time index); fixed base",state_fallback_codes=["valid","ood","low_support","zero_rank"])


def batches(ds,shuffle=False):
    for x,b,y,o in DataLoader(ds,batch_size=CFG["batch_size"],shuffle=shuffle):
        yield x.to(DEVICE),b.to(DEVICE),y.to(DEVICE),o


def fit(net,ds,sel,idx,seed):
    torch.manual_seed(seed)
    opt = torch.optim.AdamW(net.parameters(),lr=CFG["lr"],weight_decay=CFG["weight_decay"])
    best,wait,trace = np.inf,0,[]
    for epoch in range(CFG["epochs"]):
        net.train()
        for x,b,y,_ in batches(ds,True):
            loss = (net(x,b,idx)-(y-b)[:,None]).square().mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            score = sum((net(x,b,idx)-(y-b)[:,None]).square().mean().item()*len(x) for x,b,y,_ in batches(sel))/len(sel)
        trace.append(score)
        if score<best:
            best,wait,state = score,0,copy.deepcopy(net.state_dict())
        else:
            wait+=1
            if wait>=CFG["patience"]:
                break
    net.load_state_dict(state)
    return trace


def synchronize():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def count(net):
    return sum(v.numel() for v in net.parameters())


@torch.no_grad()
def calibrate(p, ds, rng, full=False):
    h = p.h
    moments = [Moments(h,full=full) for _ in range(5)]
    for x,b,y,_ in batches(ds):
        j,_,ood = p.route(x,b)
        ids = j.masked_fill(ood,0).cpu().numpy()
        r = (y-b).cpu().numpy()
        m = p.experts(x,b,p.indices).cpu().numpy()
        moments[0].add(r,m)
        for i in range(1,5):
            moments[i].add(r[ids==i],m[ids==i])
    global_m = moments[0]
    tau = .001*max(global_m.energy/global_m.n,1e-12)
    banks = {key:torch.zeros_like(p.q) for key in ["random_orth","residual_pca","single_local","single_long","single_cross"]}
    ridge = torch.zeros(5,3,device=DEVICE)
    diagnostics = {}
    for i,m in enumerate(moments):
        p.support[i] = m.n
        if i and m.n<64:
            diagnostics[i] = dict(support=m.n,fallback="global")
            continue
        omega = m.n/(m.n+128) if i else 1.
        ops = omega*m.ops/m.n + (1-omega)*global_m.ops/global_m.n
        blocks,info = solve(ops,tau)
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
            p.q[i,k,:,:r] = torch.from_numpy(m.D@q)
            p.mask[i,k,:r] = True
            banks["random_orth"][i,k,:,:r] = torch.from_numpy(m.D@noise[:,offset:offset+r])
            offset += r
            if pc_groups[k]:
                banks["residual_pca"][i,k,:,:len(pc_groups[k])] = torch.from_numpy(m.D@np.array(pc_groups[k]).T)
            single,_ = solve(ops[k:k+1],tau)
            banks[["single_local","single_long","single_cross"][k]][i,k,:,:single[0].shape[1]] = torch.from_numpy(m.D@single[0])
        w,lam = m.ridge()
        ridge[i] = torch.from_numpy(w)
        info.update(support=m.n,omega=omega,threshold=tau,ranks=widths,empirical_spectrum=np.linalg.eigvalsh(m.ops/m.n).tolist(),
                    empirical_gain=sum(float(np.sum(q*((op/m.n)@q))) for q,op in zip(blocks,m.ops)),
                    band_descriptors=[descriptors(m.D@v) for v in blocks],
                    orth_error=float(np.linalg.norm(space.T@space-np.eye(space.shape[1]))),
                    unexplained_dictionary_energy=m.outside/m.n,ridge=w.tolist(),ridge_lambda=lam)
        diagnostics[i] = info
    banks["dynamic_orth"] = p.q
    active = [i for i in range(1,5) if moments[i].n>=64]
    perm = list(range(5))
    for a,b in zip(active,active[1:]+active[:1]):
        perm[a]=b
    banks["shuffled_context"] = p.q[perm]
    banks["expert_assignment_swap"] = p.q[:,[2,0,1]]
    banks["global_orth"] = p.q[:1].expand_as(p.q)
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


def run(folder,seed):
    manifest = json.loads((folder/"cache/manifest.json").read_text())
    for name,digest in manifest["files"].items():
        if sha(folder/"cache"/name)!=digest:
            raise ValueError("cache mismatch "+name)
    dest = folder/f"seed_{seed}"
    dest.mkdir(exist_ok=True)
    cfg = dict(CFG,seed=seed)
    write(dest/"resolved_configs/plugin.json",cfg)
    common = {k:manifest[k] for k in ["dataset","backbone","backbone_commit","checkpoint_hash","native_config_id","L","H","protocol"]}
    common.update(plugin_seed=seed,C_out=len(manifest["targets"]))
    splits = manifest["splits"]
    common.update({"n_"+k:v["used"] for k,v in splits.items()})
    if not all(v["passed"] for v in splits.values()):
        write(dest/"results.json",[dict(common,status="BLOCKED_INSUFFICIENT_CALIBRATION",failure_reason=splits)])
        return
    ds = {k:Windows(folder/"cache",k) for k in splits}
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    p = Plugin(common["H"],manifest["target_indices"],dict(manifest,config=cfg),seed).to(DEVICE)
    direct = Direct().to(DEVICE)
    if (dest/"results.json").exists():
        previous=json.loads((dest/"results.json").read_text())[0]
        if any(previous[k]!=v for k,v in common.items()):
            raise ValueError("Completed results belong to another cache or protocol")
        print("Preserved completed run",dest)
        return
    if (dest/"controls.pt").exists():
        p = Plugin.load(dest/"plugin.pt").to(DEVICE)
        controls = torch.load(dest/"controls.pt",map_location=DEVICE,weights_only=True)
        direct.load_state_dict(controls["direct"])
        direct.eval()
        banks,ridge,gates = (controls[k] for k in ("banks","ridge","gates"))
        diag = p.meta["geometry_diagnostics"]
        select,_ = evaluate(p,direct,banks,ridge,ds["select"])
        trace_path = dest/"fit_receipt.json"
        receipt = json.loads(trace_path.read_text()) if trace_path.exists() else [None]*4
        finish(p,direct,banks,ridge,gates,diag,ds,dest,common,select,*receipt)
        return
    if DEVICE.type=="cuda":
        torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    trace = fit(p.experts,ds["fit"],ds["select"],p.indices,seed)
    p.eval()
    feat = torch.cat([context(x,b,p.indices) for x,b,_,_ in batches(ds["fit"])])
    p.fit_router(feat)
    banks,ridge,diag = calibrate(p,ds["geom"],rng)
    if p.h>192:
        full_plugin=copy.deepcopy(p)
        full_plugin.q.zero_()
        full_plugin.mask.zero_()
        comparison,_,full_diag=calibrate(full_plugin,ds["geom"],np.random.default_rng(seed),full=True)
        banks["full_space_orth"]=comparison["dynamic_orth"]
        write(dest/"full_space_geometry.json",full_diag)
    candidate_seconds = time.perf_counter()-start
    start = time.perf_counter()
    trace_direct = fit(direct,ConcatDataset([ds["fit"],ds["geom"]]),ds["select"],p.indices,seed)
    direct_seconds = time.perf_counter()-start
    select,_ = evaluate(p,direct,banks,ridge,ds["select"])
    gates = {k:bool(val[0]<select["base_only","raw"][0]) for (k,_),val in select.items()}
    p.enabled.fill_(gates["dynamic_orth"])
    p.meta.update(geometry_version=hashlib.sha256(p.q.cpu().numpy().tobytes()).hexdigest(),geometry_diagnostics=diag)
    p.save(dest/"plugin.pt")
    torch.save(dict(direct=direct.state_dict(),banks=banks,ridge=ridge,gates=gates),dest/"controls.pt")
    write(dest/"fit_receipt.json",[trace,trace_direct,candidate_seconds,direct_seconds])
    finish(p,direct,banks,ridge,gates,diag,ds,dest,common,select,trace,trace_direct,candidate_seconds,direct_seconds)


def finish(p,direct,banks,ridge,gates,diag,ds,dest,common,select,trace,trace_direct,candidate_seconds,direct_seconds):
    results,detail = evaluate(p,direct,banks,ridge,ds["test"],gates)
    n = len(ds["test"])
    mse,mae = results["base_only","raw"][:2]/n
    x,b,_,_ = next(batches(ds["select"]))
    with torch.inference_mode():
        latency = sync_time(lambda:p(x,b))
        loaded = Plugin.load(dest/"plugin.pt").to(DEVICE)
        torch.testing.assert_close(loaded(x,b)["prediction"],p(x,b)["prediction"])
    rows = []
    for (k,mode),(ss,sa,sr,fb,err) in results.items():
        is_orth = k in banks
        row = dict(common,plugin_variant=k,raw_or_gated=mode,status="OK",failure_reason=None,
                   base_mse=mse,base_mae=mae,plugin_mse=ss/n,plugin_mae=sa/n,delta_mse_pct=100*(mse-ss/n)/mse,
                   selection_enabled=gates[k],selection_mse=select[k,"raw"][0]/len(ds["select"]),
                   active_rank_mean=sr/n if is_orth else None,fallback_rate=fb/n if is_orth or k=="contextual_ensemble" else None,
                   attribution_error=err if is_orth else None,orth_error=max(v.get("orth_error",0.) for v in diag.values()) if k=="dynamic_orth" else None,
                   trainable_params=0 if k=="base_only" else count(direct if k=="direct_residual" else p),
                   learned_state_bytes=sum(t.numel()*t.element_size() for t in p.buffers()) if k=="dynamic_orth" else None,
                   train_seconds=direct_seconds if k=="direct_residual" else candidate_seconds if k=="dynamic_orth" else None,
                   inference_latency=latency if k=="dynamic_orth" else None, latency_batch=len(x))
        rows.append(row)
    write(dest/"geometry_diagnostics.json",diag)
    write(dest/"results.json",rows)
    with (dest/"results.csv").open("w",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    write(dest/"training.json",dict(selection_trace=trace,direct_trace=trace_direct,gates=gates,
        candidate_geometry_seconds=candidate_seconds,direct_seconds=direct_seconds,
        plugin_bytes=(dest/"plugin.pt").stat().st_size,latency_seconds_per_batch=latency,
        peak_allocated_bytes=torch.cuda.max_memory_allocated() if DEVICE.type=="cuda" else None))
    np.save(dest/"origin_raw_gains.npy",np.array(detail))
    print(dest,[(r["plugin_variant"],round(r["delta_mse_pct"],3)) for r in rows if r["raw_or_gated"]=="raw"],flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder",type=Path,nargs="+")
    parser.add_argument("--seeds",type=int,nargs="+",default=[2027])
    args = parser.parse_args()
    torch.set_num_threads(2)
    with threadpool_limits(limits=2):
        for folder in args.folder:
            for seed in args.seeds:
                run(folder,seed)
