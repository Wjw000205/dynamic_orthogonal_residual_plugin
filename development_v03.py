"""Observed ETTh1 development comparison with fixed within-family proposal curves."""
import argparse
import copy
import gc
import json
import time
from pathlib import Path
from dataclasses import asdict
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader
from threadpoolctl import threadpool_limits
from audit_v03 import OUT,V2,arrays,evaluate,resource
from analysis_v02 import routing,accumulate,subspace
from experiment import install_geometry,DEVICE
from mechanism_v03 import encoded,head_experiment
from metrics_v02 import measure
from native import sha,write
from plugin import Plugin,Direct
from settings import fingerprint
from study_v02 import MODELS,SEEDS,load_data,tensor_hash,features
from time_protocol import make_origin_blocks

CORE=("global_single_cross","routed_single_cross","global_multi","dynamic_multi")
CONTROLS=("frozen_base","ridge","contextual_ridge","direct")
PROTOCOL="ETTh1_H96_observed_development_posthoc_v03"


class ControlPath(nn.Module):
    """Non-orthogonal controls expose actual and raw curves; their single-branch gains need not add."""
    def __init__(self,method,p,net,weights,idx,selection):
        super().__init__()
        self.method,self.p,self.net,self.idx,self.selection=method,p,net,idx,selection
        if weights is not None:self.register_buffer("weights",weights)
        else:self.weights=None

    def dependency_id(self):
        return fingerprint([self.method,self.idx,tensor_hash(self),self.p.cfg.digest if self.p is not None else None,
                            self.selection.get("source_sha"),self.selection.get("checkpoint")])

    def select(self,loss,origins):
        # Selection is explicitly per origin and strictly improves on the base.
        spec={k:v for k,v in self.selection.items() if k not in ("id","binding","evidence_hash")}
        if fingerprint(np.asarray(origins).tolist())!=spec["selection_origins"]:
            raise ValueError("selection identity mismatch")
        spec.update(enabled=bool(loss[:,2].mean()<loss[:,0].mean()),base_mse=float(loss[:,0].mean()),
                    raw_mse=float(loss[:,2].mean()),evidence_hash=fingerprint(loss[:,[0,2]].tolist()),binding=self.dependency_id())
        self.selection=dict(spec,id=fingerprint(spec))
        return self.selection

    def forward(self,x,b,return_aux=False):
        if self.selection.get("id") and (fingerprint({k:v for k,v in self.selection.items() if k!="id"})!=self.selection["id"] or self.selection.get("binding")!=self.dependency_id()):
            raise ValueError("stale control selection")
        on=self.selection["enabled"]
        if not return_aux and (not on or self.method=="frozen_base"):return b
        state=None
        if self.method=="frozen_base":
            curves=None;raw=b[:,None][:,:0]
        elif self.method=="direct":
            curves=self.net(x,b,self.idx);raw=curves
        else:
            curves=self.p.experts(x,b,self.idx)
            w=self.weights[0]
            if self.method=="contextual_ridge":
                j,_,ood=self.p.route(x,b);state=j.masked_fill(ood|(self.p.support[j]<self.p.cfg.min_support),0)
                w=self.weights[state]
            raw=curves*w[...,None,None]
        v=raw*on
        pred=b+v.sum(1)
        if not return_aux:return pred
        return dict(prediction=pred,raw_prediction=b+raw.sum(1),correction=v.sum(1),components=v,
                    candidate_predictions=curves,raw_components=raw,state_id=state)


def build_control(method,folder,meta,direct_path,selection):
    p=net=w=None
    if method=="direct":
        a=torch.load(direct_path,map_location="cpu",weights_only=True)
        from settings import Config
        net=Direct(a["width"],Config(**a["config"]),len(meta["columns"]))
        net.load_state_dict(a["weights"])
    elif method!="frozen_base":
        p=Plugin.load(folder/"dynamic_multi.pt",expected=meta)
        w=p.calibration["ridge"].clone()
        p.calibration=None;p.q=torch.empty(0);p.mask=torch.empty(0,dtype=torch.bool)
    return ControlPath(method,p,net,w,meta["target_indices"],selection).to(DEVICE).eval()


@torch.no_grad()
def control_score(net,ds):
    rows=[]
    for x,b,y,_ in DataLoader(ds,batch_size=64):
        x,b,y=x.to(DEVICE),b.to(DEVICE),y.to(DEVICE)
        aux=net(x,b,True)
        pred=net(x,b)
        torch.testing.assert_close(pred,aux["prediction"],atol=3e-5,rtol=2e-5)
        errs=[(y.double()-z.double()) for z in (b,aux["raw_prediction"],pred)]
        rows.append(torch.stack([v for e in errs for v in (e.square().mean((1,2)),e.abs().mean((1,2)))],1).cpu().numpy())
    return np.concatenate(rows)


def source_family(model,seed,family,meta,ds,dest):
    src=V2/model/str(seed)
    router_path=src/("legacy/history96" if family=="legacy" else "identity_cross/combined")/"plugin.pt"
    p=Plugin.load(router_path,expected=meta).to(DEVICE)
    train_seconds=0.
    if family=="legacy":
        root=src/"legacy/proposals"
        proposals={s:np.load(root/(s+".npy"),mmap_mode="r") for s in ("geom","select","test")}
    else:
        p.meta=copy.deepcopy(p.meta)
        encoded_data={s:encoded(p,d,p.indices) for s,d in ds.items()}
        weights=dest/"frozen_encoder_dct.pt"
        if weights.exists():
            artifact=torch.load(weights,weights_only=True,map_location=DEVICE)
            assert artifact["encoder_sha"]==sha(router_path)
            p.experts.reset_heads(p.h,"dct",64,seed+3100);p.experts.to(DEVICE)
            p.experts.load_state_dict(artifact["state"]);p.experts.eval()
            train_seconds=artifact["seconds"]
            proposals={}
            with torch.no_grad():
                for s in ("geom","select","test"):
                    d=encoded_data[s]
                    proposals[s]=torch.cat([p.experts.decode(dict(enumerate([a[i:i+64] for a in d[:3]])),d[3][i:i+64],(0,1,2)).cpu()
                                              for i in range(0,len(d[-1]),64)]).numpy()
        else:
            net,trace,train_seconds,pred=head_experiment(p,encoded_data,seed,"dct",p.cfg.epochs)
            p.experts=net
            proposals={s:pred[s].numpy() for s in ("geom","select","test")}
            torch.save(dict(state=net.state_dict(),encoder_sha=sha(router_path),seconds=train_seconds,
                            trace=trace),weights)
        p.meta["decoder"]=dict(kind="dct",dim=64,seed=seed+3100)
    d={}
    for s in proposals:
        b,y=arrays(ds[s]);d[s]=dict(base=b,target=y,r=y-b,m=proposals[s])
    if family!="legacy":
        f=features(ds["geom"],p.cfg,p.indices).cpu().numpy()
        a=meta["splits"]["geom"]
        j,bad,*_=routing(p,f,ds["geom"].origins,a["start"],a["stop"])
        mom=accumulate(d["geom"]["r"],proposals["geom"],j,bad,p.cfg)
        blocks=make_origin_blocks(ds["geom"].origins,a["start"],a["stop"],96,96)
        cnt=[len(blocks)]+[sum(((j[ix]==i)&~bad[ix]).any() for ix in blocks) for i in range(1,p.cfg.prototypes+1)]
        install_geometry(p,mom,p.cfg,cnt,discovery_id=fingerprint([ds["geom"].origins.tolist(),tensor_hash(p.experts)]))
    return p,d,router_path,train_seconds


def project_path(src,method,discovery):
    p=copy.deepcopy(src)
    key={"global_single_cross":"single_cross","routed_single_cross":"single_cross","global_multi":"global_orth",
         "dynamic_multi":"dynamic_orth","shuffled":"shuffled_context"}[method]
    frame=p.calibration["banks"][key].to(DEVICE)
    if method.startswith("global"):
        frame=frame[:1].expand_as(frame)
        p.frame_policy="global"
    p.q=frame.clone()
    p.mask=p.q.ne(0).any(2)
    p.meta=dict(p.meta,geometry_version=fingerprint([discovery,key,method]))
    p.mark_ready(fingerprint([discovery,method]))
    return p.eval()


def rows_for(common,method,loss,gate,part,ds,fields):
    ids=ds.origins; a=ds.meta["splits"]["test"]
    groups=make_origin_blocks(ids,a["start"],a["stop"],96,96)
    rows=[]
    for mode,i in [("raw",2),("gated",4)]:
        base,ma,mse,mae=loss[:,[0,1,i,i+1]].mean(0)
        diff=loss[:,0]-loss[:,i]
        block=[float(diff[ix].mean()) for ix in groups]
        rows.append(dict(common,method=method,raw_or_gated=mode,gate=bool(gate),base_mse=base,base_mae=ma,mse=mse,mae=mae,
            relative_improvement=100*(1-mse/base),gain=base-mse,paired_block_gains=block,actual_test_windows=len(ids),
            heldout_block_count=len(block),local_execution=part if mode=="raw" or gate else 0.,status="OK",failure_reason=None,**fields))
    return rows


def trial(model,seed,family):
    _,meta,ds=load_data(model);dest=OUT/"real"/model/str(seed)/family;dest.mkdir(parents=True,exist_ok=True)
    p,d,source,seconds=source_family(model,seed,family,meta,ds,dest)
    dis=fingerprint([ds["geom"].origins.tolist(),tensor_hash(p.experts),sha(source),meta["files"]["geom.npy"]])
    common=dict(model=model,seed=seed,family=family,protocol=PROTOCOL,base_commit=meta["backbone_commit"],
                checkpoint_hash=meta["checkpoint_hash"],cache_hash=fingerprint(meta["files"]),config_hash=p.cfg.digest,
                candidate_hash=tensor_hash(p.experts),router_id=fingerprint([sha(source),p.cfg.context_window]),
                discovery_id=dis,train_seconds=seconds,train_count=int(family!="legacy"),
                origin_hash={s:fingerprint(v.origins.tolist()) for s,v in ds.items()},split=meta["splits"])
    # Cache comparison comes from offline curves and independent numpy routing.
    states={}
    for s in ("geom","select","test"):
        a=meta["splits"][s];f=features(ds[s],p.cfg,p.indices).cpu().numpy()
        states[s]=routing(p,f,ds[s].origins,a["start"],a["stop"])[2]
    rows=[];comparisons={};losses={};explain={}
    for method in (*CORE,"shuffled"):
        net=project_path(p,method,dis)
        with torch.no_grad():
            sel=evaluate(net,ds["select"])["loss"]
            gate=net.select(sel[:,0],sel[:,2],ds["select"].origins)
            actual=evaluate(net,ds["test"])
        loss=actual["loss"]
        st=states["test"] if net.frame_policy=="routed" else np.zeros_like(states["test"])
        bank=net.q.cpu().numpy()
        ref=measure(bank,st,d["test"],p.cfg)
        assert np.array_equal(actual["state"],st)
        assert np.array_equal(actual["rank"],net.mask.sum(-1).cpu().numpy()[st]*gate)
        error=float(np.abs(ref["rows"].mean(0)-loss[:,:4].mean(0)).max())
        if error>5e-6:raise AssertionError((method,error))
        net.save(dest/(method+".pt"))
        # Round trip validates the complete dependency identity, including selection data.
        restored=Plugin.load(dest/(method+".pt"),expected=meta)
        assert restored.gate()==gate
        rawrank=net.mask.sum(-1).cpu().numpy()[st]
        local=float(((st>0)&(rawrank.sum(1)>0)).mean())
        fields=dict(geometry_id=net.meta["geometry_version"],gate_id=net.selection["id"],ranks=net.mask.sum(-1).cpu().tolist(),
                    zero_rank=float((rawrank.sum(1)==0).mean()),reason_counts=np.bincount(actual["reason"],minlength=4).tolist(),
                    parameters=sum(v.numel() for v in net.experts.parameters()))
        rows+=rows_for(common,method,loss,gate,local,ds["test"],fields)
        losses[method]=loss
        gains=actual["gains"]
        branch=[]
        for k in range(3):
            active=rawrank[:,k]>0
            branch.append(dict(active_n=int(active.sum()),zero_rank_n=int((~active).sum()),
                    active_mean_gain=float(gains[active,0,k].mean()) if active.any() else None,
                    active_negative=float((gains[active,0,k]<0).mean()) if active.any() else None,
                    all_gain=float(gains[:,0,k].mean()),deployed_gain=float(gains[:,1,k].mean())))
        explain[method]=branch
        comparisons[method]=dict(mse_mae_error=error,attribution=actual["attribution_error"],fast=actual["fast_error"],
                   n=len(st),state_rank_mismatch=0,gate_id=net.selection["id"])
    direct_src=V2/model/str(seed)/("legacy" if family=="legacy" else "identity_cross")/"direct.pt"
    ct={}
    for method in CONTROLS:
        spec=dict(enabled=False,version="strict_positive_per_origin_S_select_v1",source_sha=sha(direct_src) if method=="direct" else sha(dest/"dynamic_multi.pt"),
                  selection_origins=common["origin_hash"]["select"],checkpoint=meta["checkpoint_hash"],method=method)
        control=build_control(method,dest,meta,direct_src,spec)
        with torch.no_grad():sel=control_score(control,ds["select"])
        spec=control.select(sel,ds["select"].origins)
        with torch.no_grad():loss=control_score(control,ds["test"])
        losses[method]=loss;ct[method]=spec
        rows+=rows_for(common,method,loss,spec["enabled"],float((states["test"]>0).mean()) if method=="contextual_ridge" else 0.,
                       ds["test"],dict(gate_id=spec["id"],geometry_id=None,parameters=sum(v.numel() for v in control.parameters())))
        if method!="direct":
            bank=p.calibration["ridge"].numpy()
            if method=="ridge":bank=bank[:1].repeat(len(bank),0)
            if method=="frozen_base":bank=None
            reference=measure(bank,states["test"],d["test"],p.cfg)["rows"].mean(0)
            err=float(abs(reference-loss[:,:4].mean(0)).max());assert err<5e-6
        else:
            v=next(r for r in json.loads(direct_src.with_name("rows.json").read_text()) if r["variant"]=="direct" and r["raw_or_gated"]=="raw")
            err=max(abs(v["plugin_mse"]-loss[:,2].mean()),abs(v["plugin_mae"]-loss[:,3].mean()));assert err<5e-6
        comparisons[method]=dict(mse_mae_error=err,n=len(loss),gate_id=spec["id"])
        del control
    for row in rows:
        i=2 if row["raw_or_gated"]=="raw" else 4
        row["gain_vs_global_multi"]=float((losses["global_multi"][:,i]-losses[row["method"]][:,i]).mean())
        row["gain_vs_global_single_cross"]=float((losses["global_single_cross"][:,i]-losses[row["method"]][:,i]).mean())
        row["gain_vs_routed_single_cross"]=float((losses["routed_single_cross"][:,i]-losses[row["method"]][:,i]).mean())
    np.savez_compressed(dest/"paired_losses.npz",origins=ds["test"].origins,**losses)
    write(dest/"controls.json",ct);write(dest/"results.json",rows);write(dest/"explanation.json",explain);write(dest/"parity.json",comparisons)
    write(dest/"run.json",dict(**common,resolved_config=asdict(p.cfg),decoder=p.meta.get("decoder"),direct=str(direct_src),direct_sha=sha(direct_src)))
    print(model,seed,family,flush=True)


def benchmark(model):
    from verify_v02 import frozen_native
    from cache import FrozenNative
    folder,meta,ds=load_data(model)
    net,n,_,_,_=frozen_native(model,folder,meta);base=FrozenNative(net,96,meta["target_indices"]).eval()
    x=next(iter(DataLoader(ds["select"],batch_size=n)))[0].to(DEVICE)
    costs=[]
    with torch.no_grad():
        t0=resource(lambda:base(x),[base],n)
        for file in sorted((OUT/"real"/model).glob("*/*/run.json")):
            dest=file.parent;common=json.loads(file.read_text());ct=json.loads((dest/"controls.json").read_text())
            for method in (*CORE,"shuffled",*CONTROLS):
                if method in ct:
                    cp=Path(common["direct"]);assert sha(cp)==common["direct_sha"]
                    spec=ct[method]
                    assert fingerprint({k:v for k,v in spec.items() if k!="id"})==spec["id"]
                    src=cp if method=="direct" else dest/"dynamic_multi.pt"
                    assert spec["source_sha"]==sha(src)
                    p=build_control(method,dest,meta,cp,spec)
                else:p=Plugin.load(dest/(method+".pt"),expected=meta).to(DEVICE)
                for aux in (False,True):
                    stat=resource(lambda:p(x,base(x),return_aux=aux),[base,p],n)
                    costs.append(dict(model=model,seed=common["seed"],family=common["family"],method=method,path="full_aux" if aux else "prediction_only",
                              gate=ct[method]["enabled"] if method in ct else p.gate(),base_ms=t0["ms"],
                              extra_ms=stat["ms"]-t0["ms"],relative=stat["ms"]/t0["ms"],**stat))
                del p;gc.collect()
    pd.DataFrame(costs).to_csv(OUT/"real"/model/"costs.csv",index=False)


if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--benchmark",choices=MODELS);args=ap.parse_args()
    torch.set_num_threads(2)
    with threadpool_limits(limits=1):
        if args.benchmark:benchmark(args.benchmark)
        else:
            decision=json.loads((OUT/"expansion_decision.json").read_text())
            for model in MODELS:
                for seed in SEEDS:
                    for family in (["legacy","fixed_dct"] if decision["decoder_real_extension"] else ["legacy"]):
                        trial(model,seed,family)
