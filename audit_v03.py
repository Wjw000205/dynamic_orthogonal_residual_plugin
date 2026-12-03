"""One native test traversal per base, and independent plugin-level full-origin replay."""
import argparse
import gc
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from cache import FrozenNative
from study_v02 import load_data,features,DEVICE,MODELS,SEEDS,tensor_hash
from analysis_v02 import routing
from verify_v02 import frozen_native
from native import sha,write
from plugin import Plugin,Direct
from settings import Config,fingerprint

OUT=Path("reports_v03")
V2=Path("reports_v02/runs")


def arrays(ds):
    b=np.asarray(ds.base)
    y=np.stack([ds[i][2] for i in range(len(ds))])
    return b,y


def evaluate(p,ds,parity=None):
    parts=[]
    ids=[];ranks=[];reasons=[];gains=[]
    delta_error=attr=0.
    for x,b,y,o in DataLoader(ds,batch_size=64):
        x,b,y=x.to(DEVICE),b.to(DEVICE),y.to(DEVICE)
        out=p(x,b)
        fast=p(x,b,return_aux=False)
        d=float((out["prediction"]-fast).abs().max())
        delta_error=max(delta_error,d)
        torch.testing.assert_close(fast,out["prediction"],atol=3e-5,rtol=2e-5)
        r=y.double()-b.double()
        def errors(key):
            e=y.double()-out[key].double()
            return e.square().mean((1,2)),e.abs().mean((1,2))
        raw,ma=errors("raw_prediction");act,aa=errors("prediction")
        base=r.square().mean((1,2))
        g=[]
        for key,mse in [("raw_components",raw),("components",act)]:
            v=out[key].double()
            gain=(2*r[:,None]*v-v.square()).mean((2,3))
            attr=max(attr,float((gain.sum(1)-(base-mse)).abs().max()))
            g.append(gain.cpu().numpy())
        gains.append(np.stack(g,axis=1))
        parts.append(torch.stack([base,r.abs().mean((1,2)),raw,ma,act,aa],1).cpu().numpy())
        ids.extend(out["state_id"].tolist());ranks.extend(out["effective_ranks"].tolist());reasons.extend(out["fallback_reason"].tolist())
    return dict(loss=np.concatenate(parts),state=np.array(ids),rank=np.array(ranks),reason=np.array(reasons),
                gains=np.concatenate(gains),fast_error=delta_error,attribution_error=attr)


def resource(fn,modules,batch):
    gc.collect()
    if DEVICE.type=="cuda":
        torch.cuda.empty_cache()
    participating=set()
    hooks=[]
    for net in modules:
        for layer in net.modules():
            def record(m,args,out):
                participating.update(id(v) for v in m.parameters(recurse=False))
            hooks.append(layer.register_forward_hook(record))
    fn()
    for h in hooks:h.remove()
    for _ in range(4):fn()
    gpu=DEVICE.type=="cuda"
    if gpu:
        torch.cuda.synchronize()
        resident=torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
    start=time.perf_counter()
    for _ in range(12):fn()
    if gpu:torch.cuda.synchronize()
    ms=(time.perf_counter()-start)*1000/12
    params={id(v):v for m in modules for v in m.parameters()}
    buffers={id(v):v for m in modules for v in m.buffers()}
    size=lambda v:v.numel()*v.element_size()
    return dict(ms=ms,batch=batch,resident_parameter_bytes=sum(map(size,params.values())),
                resident_buffer_bytes=sum(map(size,buffers.values())),participating_params=sum(params[i].numel() for i in participating),
                resident_params=sum(v.numel() for v in params.values()),resident_gpu_allocated=resident if gpu else None,
                peak_gpu_allocated=torch.cuda.max_memory_allocated() if gpu else None,
                peak_increment=torch.cuda.max_memory_allocated()-resident if gpu else None)


@torch.no_grad()
def audit(model,reuse_native=False):
    folder,meta,ds=load_data(model)
    net,n,checkpoint,commit,basehash=frozen_native(model,folder,meta)
    base=FrozenNative(net,96,meta["target_indices"]).eval()
    origins=ds["test"].origins.tolist()
    path=OUT/"parity"/(model+".json")
    if reuse_native:
        evidence=json.loads(path.read_text())
        assert evidence["checkpoint"]==sha(checkpoint) and evidence["test_origins"]==origins and evidence["source_sha" if "source_sha" in evidence else "base_sha"]==commit
        native_err=evidence["native_error"]
        costs=[]
    else:
        actual=[];native_err=0.
        for x,b,y,o in DataLoader(ds["test"],batch_size=n):
            pred=base(x.to(DEVICE)).cpu()
            torch.testing.assert_close(pred,b,atol=3e-5,rtol=2e-5)
            native_err=max(native_err,float((pred-b).abs().max()));actual.extend(o.tolist())
        del x,b,y,pred
        assert actual==origins
        x=next(iter(DataLoader(ds["select"],batch_size=n)))[0].to(DEVICE)
        bc=resource(lambda:base(x),[base],n)
        costs=[dict(method="base_only",model=model,**bc)]
    result=[]
    old=pd.read_csv("reports_v02/results.csv")
    for path in sorted((V2/model).glob("*/*/*/plugin.pt")):
        seed=int(path.parents[2].name);name=path.parent.name
        p=Plugin.load(path,expected=meta,legacy_replay=True).to(DEVICE)
        assert p.stage=="LEGACY_REPLAY_UNBOUND"
        # Auxiliary control banks are offline CPU tensors and do not reside on the GPU.
        d=evaluate(p,ds["test"])
        cfg=p.cfg
        ff=features(ds["test"],cfg,p.indices).cpu().numpy()
        split=meta["splits"]["test"]
        proto,ood,state,_=routing(p,ff,ds["test"].origins,split["start"],split["stop"])
        low=p.support.cpu().numpy()[proto]<cfg.min_support
        rr=p.mask.cpu().numpy()[state].sum(-1)*bool(p.enabled)
        reason=np.where(ood,1,np.where(low,2,np.where(~p.mask.cpu().numpy()[state].any((1,2)),3,0)))
        refstate=np.load(path.with_name("test_states.npy"))
        mis=(state!=d["state"])|(state!=refstate)|(rr!=d["rank"]).any(1)|(reason!=d["reason"])
        if mis.any():
            raise ValueError(f"{name} route mismatch at {ds['test'].origins[mis].tolist()}")
        means=d["loss"].mean(0)
        errors=[]
        for mode,index in [("raw",2),("gated",4)]:
            row=old[(old.backbone==model)&(old.seed==seed)&(old.router==name)&(old.variant=="dynamic_orth")&(old.raw_or_gated==mode)].iloc[0]
            assert bool(row.gate)==bool(p.enabled)
            errors.extend(abs(means[index:index+2]-[row.plugin_mse,row.plugin_mae]).tolist())
        archived=json.loads(path.with_name("explanation.json").read_text())
        branch_error=float(np.abs(d["gains"].mean(0)-np.array([archived["raw_signed_gain"],archived["actual_signed_gain"]])).max())
        if max(errors+[branch_error])>5e-6:raise AssertionError((path,errors,branch_error))
        # Same learned objects, but imported through the safe normal loader.
        selected=Plugin.load(path,expected=meta).to(DEVICE)
        assert selected.stage=="GEOMETRY_READY_UNSELECTED" and not selected.gate()
        v=evaluate(selected,ds["select"])["loss"]
        selected.select(v[:,0],v[:,2],ds["select"].origins)
        assert selected.gate()==p.gate()
        del p
        new=evaluate(selected,ds["test"])
        assert np.array_equal(new["state"],state) and np.max(abs(new["loss"]-d["loss"]))<5e-6
        result.append(dict(model=model,seed=seed,router=name,n=len(origins),state_rank_reason_mismatches=int(mis.sum()),
            legacy_replay_error=max(errors),explicit_selection_error=float(np.max(abs(new["loss"]-d["loss"]))),
            branch_gain_error=branch_error,fast_error=d["fast_error"],attribution_error=d["attribution_error"],
            gate=selected.gate(),gate_id=selected.selection["id"],raw_mse=means[2],actual_mse=means[4],candidate_hash=tensor_hash(selected.experts)))
        for aux in (() if reuse_native else (False,True)):
            fn=lambda:selected(x,base(x),return_aux=aux)
            cost=resource(fn,[base,selected],n)
            costs.append(dict(model=model,seed=seed,router=name,method="full_aux" if aux else "prediction_only",**cost))
        del selected
    for row in costs:row.update(relative=row["ms"]/bc["ms"],extra_ms=row["ms"]-bc["ms"])
    write(OUT/("parity_final" if reuse_native else "parity")/(model+".json"),dict(native_reused=reuse_native,source_files={f:sha(Path(f)) for f in ("plugin.py","audit_v03.py","geometry.py","experiment.py")},base_sha=commit,checkpoint=sha(checkpoint),native_error=native_err,
          test_origins=origins,native_traversals=1,base_hash=basehash,rows=result))
    if not reuse_native:pd.DataFrame(costs).to_csv(OUT/"parity"/(model+"_cost.csv"),index=False)

if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("model",choices=MODELS)
    torch.set_num_threads(2)
    parser.add_argument("--reuse-native",action="store_true")
    args=parser.parse_args();audit(args.model,args.reuse_native)
