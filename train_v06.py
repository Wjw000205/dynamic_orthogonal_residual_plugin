"""Six paired training runs. Score/export can be restarted without optimizing again."""
import copy
import hashlib
import subprocess
import time
from pathlib import Path
import torch
from adapt_v05 import SEEDS,read
from component_v06 import ComponentPlugin,atomic_save
from evaluate_v04 import digest
from experiment import DEVICE,batches
from factorial_v02 import generate
from native import sha,write
from plugin import Plugin
from settings import fingerprint
from study_v02 import tensor_hash
from verify_v06 import OUT,coeff_loss


def clock():
    if DEVICE.type=="cuda": torch.cuda.synchronize()
    return time.perf_counter()


def folder(seed,cap):
    return OUT/"runs"/str(seed)/f"GROUP_CAP{cap}"


def source(seed):
    path=Path(f"reports_v05/runs/{seed}/dct/SPACE_MATCHED.pt")
    expected=read(path.with_suffix(".json"))
    if sha(path)!=expected["new_checkpoint_sha"]: raise ValueError("v05 source identity mismatch")
    return Plugin.load(path).to(DEVICE).eval(),sha(path)


@torch.no_grad()
def cache(p,ds):
    chunks=[]
    for x,b,y,_ in batches(ds,cfg=p.cfg):
        ctx,queries,state,*_=p.encode(x,b)
        chunks.append((ctx,queries,state,b,y))
    return tuple(torch.cat(parts) for parts in zip(*chunks))


def predictions(p,data,ids,slots):
    ctx,query,state,b,y=(v[ids] for v in data)
    _,q,mask,m,_,parts,_=p.compute(ctx,query,state,slots)
    return b+parts.sum(1),q,m,y-b,mask


@torch.no_grad()
def losses(p,data):
    slots=torch.unique(p.owner[p.owner>=0],sorted=True)
    out=[]
    for ids in torch.arange(len(data[0]),device=DEVICE).split(64):
        pred=predictions(p,data,ids,slots)[0]
        y=data[-1][ids].double(); b=data[-2][ids].double()
        out.append(torch.stack(((y-b).square().mean((1,2)),(y-pred.double()).square().mean((1,2))),1))
    return torch.cat(out).cpu().numpy()


def active_rotations(rotations,participating,unfrozen):
    updated=[]
    for a,on in zip(rotations,participating):
        if not on or not unfrozen:
            a.grad=None
        updated.append(a.grad is not None)
    return updated


def train(p,train_data,select,seed,cap,ident,*,train_rotations=True,destination=None):
    opt=torch.optim.AdamW([{"params":p.predictor.parameters()},{"params":p.rotations.parameters()}],
                          lr=.001,weight_decay=.0001)
    slots=torch.unique(p.owner[p.owner>=0],sorted=True)
    initial=tensor_hash(p.predictor)
    active_states=torch.tensor([r>0 for r in p.ranks],device=DEVICE)
    gen=torch.Generator().manual_seed(seed+6100)
    schedule=hashlib.sha256()
    start=clock()
    if DEVICE.type=="cuda": torch.cuda.reset_peak_memory_stats()
    vs=clock();best=float(losses(p,select)[:,1].mean());validation=clock()-vs
    best_state=copy.deepcopy(p.state_dict());best_ep=0
    trace=[dict(epoch=0,select_raw_mse=best,loss=None)]
    steps=0
    updates=[0]*len(p.ranks)
    for ep in range(1,101):
        running=torch.zeros((),device=DEVICE)
        seen=0
        rotate=train_rotations and ep>10
        p.rotations.requires_grad_(rotate)
        order=torch.randperm(len(train_data[0]),generator=gen)
        schedule.update(order.numpy().tobytes())
        p.train()
        for ids in order.to(DEVICE).split(64):
            state=train_data[2][ids]
            used=torch.bincount(state,minlength=len(p.ranks)).bool()&active_states
            participating=used.tolist()
            if not any(participating): continue
            _,q,m,r,_=predictions(p,train_data,ids,slots)
            loss=coeff_loss(q,m,r)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            for j,updated in enumerate(active_rotations(p.rotations,participating,rotate)):
                updates[j]+=int(updated)
            opt.step()
            steps+=1
            running+=loss.detach()*len(ids)
            seen+=len(ids)
        p.eval()
        vs=clock();val=float(losses(p,select)[:,1].mean());validation+=clock()-vs
        value=float(running/len(order))
        if not torch.isfinite(torch.tensor([value,val])).all(): raise FloatingPointError((ep,value,val))
        trace.append(dict(epoch=ep,loss=value,select_raw_mse=val,nonempty_batch_samples=seen))
        if val<best:
            best=val;best_ep=ep;best_state=copy.deepcopy(p.state_dict())
    duration=clock()-start
    p.load_state_dict(best_state)
    p.eval()
    record=dict(seed=seed,cap=cap,initial_shared=initial,batch_order=schedule.hexdigest(),sources=ident,
                epochs=100,steps=steps,state_updates=updates,best_epoch=best_ep,best_select=best,trace=trace,
                validation_seconds=validation,train_seconds=duration-validation,device=str(DEVICE),
                peak_gpu_allocated=torch.cuda.max_memory_allocated() if DEVICE.type=="cuda" else None,
                shared_parameters=sum(v.numel() for v in p.predictor.parameters()),
                rotation_parameters=sum(a.numel() for a in p.rotations),
                optimizer_participating_parameters=sum(v.numel() for v in opt.state),
                union_hash=digest(p.union),source_columns=p.meta["source_columns"],owner=p.owner.tolist())
    dest=folder(seed,cap) if destination is None else Path(destination)
    record["train_rotations"]=train_rotations
    then=clock()
    atomic_save(dest/"best.pt",dict(model=p.bundle(),training=record))
    write(dest/"receipt.json",dict(status="OK",best_sha=sha(dest/"best.pt"),atomic_export_seconds=clock()-then))


def main():
    assert read(OUT/"structural_checks.json")["status"]=="OK"
    for seed in SEEDS:
        try:
            orig,source_sha=source(seed)
        except (OSError,ValueError,RuntimeError) as exc:
            for cap in (1,6):
                write(folder(seed,cap)/"failure.json",dict(status="BLOCKED_SOURCE",reason=repr(exc)))
            continue
        data=generate(4,seed,"core")[0]
        old=read(Path(f"reports_v05/runs/{seed}/dct/source.json"))["samples"]
        assert all(digest(*d[0].tensors)==old[s] for s,d in data.items())
        packed=None
        for cap in (1,6):
            dest=folder(seed,cap)
            if (dest/"best.pt").exists():
                saved=torch.load(dest/"best.pt",weights_only=True,map_location="cpu")
                if (dest/"receipt.json").exists():
                    assert read(dest/"receipt.json")["best_sha"]==sha(dest/"best.pt")
                record=saved["training"]
                assert record["sources"]["source_sha"]==source_sha and record["cap"]==cap
                assert record["sources"]["samples"]==old and record["epochs"]==100 and len(record["trace"])==101
                ComponentPlugin.restore(saved["model"])
                continue
            torch.manual_seed(seed+6000)
            p=ComponentPlugin.from_legacy(orig,cap).to(DEVICE)
            if packed is None:
                t=clock()
                packed={s:cache(p,data[s][0]) for s in ("fit","select")}
                seconds=clock()-t
                ident=dict(source_sha=source_sha,source_selection=orig.selection["id"],samples=old,
                        encoded_hashes={s:digest(*v) for s,v in packed.items()},encoding_cache_seconds=seconds,
                        code=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip())
            try:
                train(p,packed["fit"],packed["select"],seed,cap,ident)
                print(seed,cap,"saved",flush=True)
            except (RuntimeError,FloatingPointError) as exc:
                write(dest/"failure.json",dict(status="FAILED",reason=repr(exc)))
                print(seed,cap,repr(exc),flush=True)


if __name__=="__main__":
    main()
