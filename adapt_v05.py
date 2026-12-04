"""Matched head adaptation on archived, immutable K1_multi temporal frames."""
import copy
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch

from audit_v03 import evaluate
from evaluate_v04 import SEEDS, digest, encoder
from experiment import DEVICE, batches
from factorial_v02 import generate
from native import sha, write
from plugin import Plugin, project_candidates, query
from settings import fingerprint
from study_v02 import tensor_hash

V4 = Path("reports_v04")
OUT = Path("reports_v05")
METHOD = "fixed_geometry_head_adaptation"
GROUPS = ("FULL_MATCHED", "SPACE_MATCHED")
HEADS = (0, 1, 2)


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def src_path(seed, kind):
    return V4/"synthetic"/str(seed)/kind/"K1_multi.pt"


def run_dir(seed, kind):
    return OUT/"runs"/str(seed)/kind


def frozen_ids(p):
    state=p.experts.state_dict()
    enc=encoder(state)
    return dict(encoder=digest(*(enc[k] for k in sorted(enc))),
                time_basis=digest(state["time_basis"]) if "time_basis" in state else None,
                frame_content_id=digest(p.q,p.mask), router=digest(p.mean,p.std,p.centers,p.cutoff,p.nproto),
                support=digest(p.support,p.block_support), frame_policy=p.frame_policy,
                config=p.cfg.digest, targets=list(p.indices),columns=p.meta["columns"])


def checked_source(seed,kind,data):
    arch=Path("reports_v03")/"synthetic"/str(seed)/(kind+"_400.pt")
    cp=src_path(seed,kind)
    old_audit=read(V4/"artifact_audit.json")
    expected=read(V4/"v04_manifest.json")["synthetic_selections"]
    def historical(mapping,path):
        return {k.replace(chr(92),"/"):v for k,v in mapping.items()}[path.as_posix()]
    arch_info=historical(old_audit,arch)
    for path,checksum in ((arch,arch_info["sha256"]),(cp,historical(expected,cp))):
        if not path.is_file() or path.stat().st_size<512:
            raise FileNotFoundError(f"missing materialized artifact {path}")
        if sha(path)!=checksum:
            raise ValueError(f"source hash mismatch {path}")
    p=Plugin.load(cp)
    old=torch.load(arch,map_location="cpu",weights_only=True)
    state=p.experts.state_dict()
    assert state.keys()==old.keys() and all(torch.equal(v,old[k]) for k,v in state.items())
    assert p.stage in ("SELECTED_ON","SELECTED_OFF") and p.experts.decoder_kind==kind
    assert tensor_hash(p.experts)==arch_info["candidate"]
    config=read(V4/"resolved_configs.json")[str(seed)]
    samples={part:digest(*d[0].tensors) for part,d in data.items()}
    assert all(h==config["splits"][part]["samples"] for part,h in samples.items())
    original=dict(source_checkpoint=cp.as_posix(),source_sha=sha(cp),historical_weights=arch.as_posix(),
                  historical_sha=sha(arch),source_candidate=tensor_hash(p.experts),source_heads=tensor_hash(p.experts.heads),
                  source_discovery_id=p.discovery,source_selection_id=p.selection["id"],generator=config["generator"],
                  samples=samples,**frozen_ids(p))
    assert original["encoder"]==arch_info["encoder"] and original["router"]==config["router_id"]
    return p.to(DEVICE).eval(),original


@torch.no_grad()
def fixed_cache(p,ds):
    """Use the deployment selector itself, retaining un-gated columns regardless of the gate."""
    chunks=[]
    for x,b,y,_ in batches(ds,cfg=p.cfg):
        out=p(x,b)
        j=out["state_id"]
        views=p.experts.encode_views(x,p.indices,HEADS)
        chunks.append([*(views[k] for k in HEADS),query(x,b,p.indices),b,y,j,p.mask[j].any(-1)])
    fields=[torch.cat(parts) for parts in zip(*chunks)]
    return dict(views=fields[:3],query=fields[3],base=fields[4],y=fields[5],state=fields[6],active=fields[7])


def curves(p,cache,idx):
    views={k:v[idx] for k,v in enumerate(cache["views"])}
    return p.experts.decode(views,cache["query"][idx],HEADS)


def basis(p,cache,idx):
    j=cache["state"][idx]
    return (p.q[j]*p.mask[j][:,:,None,:]).detach()


def objective(method,m,r,q,active):
    diff=m-r[:,None]
    if method=="FULL_MATCHED":
        return (diff.square()*active[:,:,None,None]).sum()/m.numel()
    if method!="SPACE_MATCHED":
        raise ValueError(method)
    return (q.transpose(-1,-2)@diff).square().sum()/m.numel()


def step_active(opt,heads,active):
    """Clear all AdamW state transitions on minibatch-inactive heads."""
    keep=active.any(0).tolist()
    for k,on in enumerate(keep):
        if not on:
            for param in heads[k].parameters():
                param.grad=None
    if any(keep):
        opt.step()
    return keep


@torch.no_grad()
def raw_validation(p,cache):
    values=[]
    for ids in torch.arange(len(cache["y"]),device=DEVICE).split(64):
        _,v=project_candidates(basis(p,cache,ids),curves(p,cache,ids))
        pred=cache["base"][ids]+v.sum(1)
        values.append((cache["y"][ids].double()-pred.double()).square().mean((1,2)))
    return float(torch.cat(values).mean())


def allowed_heads(p):
    usable=(p.support>=p.cfg.min_support)
    usable[0]=True
    if p.frame_policy=="global":
        usable[1:]=False
    else:
        usable[int(p.nproto)+1:]=False
    return p.mask[usable].any((0,2)).tolist()


def gradients(p,cache):
    ids=torch.arange(min(64,len(cache["y"])),device=DEVICE)
    m=curves(p,cache,ids)
    r=cache["y"][ids]-cache["base"][ids]
    q=basis(p,cache,ids)
    coeff=objective("SPACE_MATCHED",m,r,q,cache["active"][ids])
    _,parts=project_candidates(q,m-r[:,None])
    space=parts.square().mean()
    _,v=project_candidates(q,m)
    raw=(r-v.sum(1)).square().mean()
    proj=q@(q.transpose(-1,-2)@r[:,None])
    perp=(r-proj.sum(1)).square().mean()
    params=[v for v in p.experts.heads.parameters() if v.requires_grad]
    grads=[torch.autograd.grad(loss,params,retain_graph=True) for loss in (coeff,space,raw)]
    check={}
    for label,a,b in [("loss",space,coeff),("raw_mse",raw,perp+3*space),
                      ("grad_space_coeff",torch.cat([v.flatten() for v in grads[1]]),torch.cat([v.flatten() for v in grads[0]])),
                      ("grad_raw_3space",torch.cat([v.flatten() for v in grads[2]]),3*torch.cat([v.flatten() for v in grads[1]]))]:
        torch.testing.assert_close(a,b,atol=3e-5,rtol=2e-5)
        scale=b.detach().abs().max().item()
        err=(a-b).detach().abs().max().item()
        check[label]=dict(max_abs=err,max_relative_to_peak=err/scale if scale else None,reference_peak=scale)
    return check


def train(source,origin,cache,ds,method,dest):
    p=copy.deepcopy(source)
    p.mark_ready(source.discovery)
    p.calibration=None
    # Operator gains describe the discovery candidate; the source checkpoint retains them.
    p.meta.pop("geometry_diagnostics",None)
    p.requires_grad_(False).eval()
    heads=p.experts.heads
    allowed=allowed_heads(p)
    for head,on in zip(heads,allowed):
        head.requires_grad_(on)
        head.train(on)
    if not any(allowed) or not cache["fit"]["active"].any():
        return dict(status="NO_ACTIVE_SUBSPACE",steps=0)
    trainable={name:v.numel() for name,v in p.named_parameters() if v.requires_grad}
    params=[v for v in p.parameters() if v.requires_grad]
    opt=torch.optim.AdamW(params,lr=.001,weight_decay=.0001)
    assert len(opt.state)==0
    torch.manual_seed(p.seed+5200)
    check=gradients(p,cache["fit"])
    torch.manual_seed(p.seed+5200)
    rng=torch.Generator().manual_seed(p.seed+5100)
    order_hash=hashlib.sha256()
    p.eval()
    best=raw_validation(p,cache["select"])
    best_epoch=0
    best_heads=copy.deepcopy(heads.state_dict())
    history=[dict(epoch=0,train_loss=None,select_raw_mse=best)]
    used=np.zeros(3,dtype=int)
    steps=0
    skips=0
    fit=cache["fit"]
    start=time.perf_counter()
    for epoch in range(1,101):
        for head,on in zip(heads,allowed):
            head.train(on)
        order=torch.randperm(len(fit["y"]),generator=rng)
        order_hash.update(order.numpy().tobytes())
        total=torch.zeros((),device=DEVICE)
        for ids in order.to(DEVICE).split(64):
            m=curves(p,fit,ids)
            loss=objective(method,m,fit["y"][ids]-fit["base"][ids],basis(p,fit,ids),fit["active"][ids])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            keep=step_active(opt,heads,fit["active"][ids])
            used+=keep
            steps+=int(any(keep))
            skips+=int(not any(keep))
            total+=loss.detach()*len(ids)
        p.eval()
        value=raw_validation(p,cache["select"])
        train_loss=float(total/len(order))
        if not np.isfinite([value,train_loss]).all():
            raise FloatingPointError(f"nonfinite loss at epoch {epoch}")
        history.append(dict(epoch=epoch,train_loss=train_loss,select_raw_mse=value))
        if value<best:
            best,best_epoch,best_heads=value,epoch,copy.deepcopy(heads.state_dict())
    seconds=time.perf_counter()-start
    dropout_id=digest(torch.cuda.get_rng_state() if DEVICE.type=="cuda" else torch.get_rng_state())
    heads.load_state_dict(best_heads,strict=True)
    p.eval()
    assert frozen_ids(p)==frozen_ids(source)
    for key,val in p.state_dict().items():
        if key!="enabled" and not key.startswith("experts.heads."):
            assert torch.equal(val,source.state_dict()[key]),key
    current=tensor_hash(p.experts)
    lineage=dict(method=METHOD,objective=method,current_candidate_id=current,best_epoch=best_epoch,**origin)
    p.meta=dict(p.meta,adaptation=lineage)
    p.mark_ready(fingerprint(lineage))
    assert not p.gate() and p.selection is None
    # Persist the selected, un-gated weights before calling the independent scorer.
    p.save(dest/(method+".pending.pt"))
    with torch.no_grad():
        sel=evaluate(p,ds)["loss"]
    assert abs(sel[:,2].mean()-best)<5e-6
    p.select(sel[:,0],sel[:,2],ds.tensors[3].numpy())
    assert p.selection["id"]!=source.selection["id"]
    p.save(dest/(method+".pt"))
    (dest/(method+".pending.pt")).unlink()
    return dict(status="OK",trainable=trainable,allowed=allowed,seconds=seconds,steps=steps,skipped=skips,
                per_head_updates=used.tolist(),per_epoch_supervised=fit["active"].sum(0).tolist(),epochs=100,
                best_epoch=best_epoch,best_select_mse=best,trace=history,gradient_checks=check,
                batch_order_id=order_hash.hexdigest(),dropout_end_id=dropout_id,selection=p.selection,
                new_checkpoint_sha=sha(dest/(method+".pt")),lineage=lineage,frozen_before=frozen_ids(source),frozen_after=frozen_ids(p))


def main():
    for seed in (2028,2029,2027):
        data,_=generate(4,seed,"core")
        for kind in ("scalar","dct"):
            dest=run_dir(seed,kind)
            dest.mkdir(parents=True,exist_ok=True)
            try:
                source,origin=checked_source(seed,kind,data)
                cache={s:fixed_cache(source,data[s][0]) for s in ("fit","select")}
                for s,c in cache.items():
                    origin[s+"_cache_id"]=digest(*c["views"],c["query"],c["state"],c["active"],c["base"],c["y"])
                write(dest/"source.json",origin)
            except (FileNotFoundError,ValueError,RuntimeError,AssertionError) as exc:
                write(dest/"blocked.json",dict(status="BLOCKED_MISSING_ARTIFACT" if isinstance(exc,FileNotFoundError) else "BLOCKED_IDENTITY_MISMATCH",reason=repr(exc)))
                continue
            for method in GROUPS:
                try:
                    result=train(source,origin,cache,data["select"][0],method,dest)
                except (FloatingPointError,RuntimeError,AssertionError) as exc:
                    result=dict(status="FAILED_NUMERICAL" if not isinstance(exc,torch.cuda.OutOfMemoryError) else "BLOCKED_RUNTIME",reason=repr(exc))
                write(dest/(method+".json"),result)
                print(seed,kind,method,result["status"],result.get("best_epoch"),result.get("reason",""),flush=True)


if __name__=="__main__":
    main()
