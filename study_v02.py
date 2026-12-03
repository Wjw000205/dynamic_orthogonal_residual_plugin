"""v0.2 ETTh1 development suite. Reads v0 artifacts, writes only under reports_v02."""
import argparse
import copy
import hashlib
import json
import subprocess
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import ConcatDataset
from threadpoolctl import threadpool_limits
from analysis_v02 import accumulate,block_diagnostic,partition,routing,subspace
from cache import Windows
from experiment import DEVICE,batches,count,fit,install_geometry,sync_time
from metrics_v02 import candidate_diag,components,measure,methods
from native import sha,write
from plugin import Plugin,Direct,context
from settings import Config,fingerprint,matrix

DEST=Path("reports_v02")
MODELS=("DLinear","PatchTST","OLinear")
PROTOCOL="ETTh1_observed_development_labeled_posthoc"
FILES=("settings.py","plugin.py","geometry.py","experiment.py","analysis_v02.py","metrics_v02.py","study_v02.py","cache.py")
SEEDS=(2027,2028,2029)


def source():
    return dict(code_commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
                code_hash=fingerprint({f:sha(Path(f)) for f in FILES}))


def tensor_hash(net):
    h=hashlib.sha256()
    for key,v in sorted(net.state_dict().items()):
        h.update(key.encode())
        h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def load_data(model):
    folder=Path("reports")/f"ETTh1_{model}_96"
    meta=json.loads((folder/"cache/manifest.json").read_text())
    for f,digest in meta["files"].items():
        if sha(folder/"cache"/f)!=digest:
            raise ValueError("cache checksum "+f)
    checkpoints=list((folder/"ckpt").rglob("checkpoint.pth"))
    if len(checkpoints)!=1 or sha(checkpoints[0])!=meta["checkpoint_hash"]:
        raise ValueError("checkpoint checksum")
    return folder,meta,{s:Windows(folder/"cache",s) for s in meta["splits"]}


@torch.no_grad()
def features(ds,cfg,idx):
    return torch.cat([context(x,b,idx,cfg) for x,b,_,_ in batches(ds,cfg=cfg)])


def old_plugin(folder,meta,seed):
    return Plugin.load(folder/f"seed_{seed}/plugin.pt",expected=meta).to(DEVICE).eval()


def audit():
    record={}
    previous=json.loads(Path("reports/results.json").read_text())
    for model in MODELS:
        folder,meta,ds=load_data(model)
        old=old_plugin(folder,meta,2027)
        net_hash=tensor_hash(old.experts)
        stats={}
        for name in ("legacy","history96","geom_no_ood_filter"):
            cfg=matrix(2027)[name]
            p=Plugin(96,old.indices,meta,cfg=cfg).to(DEVICE).eval()
            p.experts.load_state_dict(old.experts.state_dict())
            ff={s:features(dataset,cfg,p.indices) for s,dataset in ds.items()}
            p.fit_router(ff["fit"])
            if name!="history96":
                for k in ("centers","mean","std","cutoff","nproto"):
                    getattr(p,k).copy_(getattr(old,k))
            s=meta["splits"]["geom"]
            proto,ood,_,_=routing(p,ff["geom"].cpu().numpy(),ds["geom"].origins,s["start"],s["stop"])
            counts=np.bincount(proto[~ood] if cfg.filter_geometry_ood else proto,minlength=5)
            p.support.copy_(torch.tensor([len(proto),*counts[1:]]))
            splitdiag={}
            for key,v in ff.items():
                a=meta["splits"][key]
                _,_,_,splitdiag[key]=routing(p,v.cpu().numpy(),ds[key].origins,a["start"],a["stop"])
                # Geometry has not been installed in this pre-fit coverage audit.
                for field in ("local_correction","global_correction","zero_correction","reason_counts","trigger_zero_rank"):
                    splitdiag[key].pop(field)
            stats[name]=dict(support=counts[1:].tolist(),split=splitdiag,candidate_hash=net_hash)
        means={}
        for key in ("dynamic_orth","single_cross"):
            vals=[x["delta_mse_pct"] for x in previous if x["H"]==96 and x["backbone"]==model and x["plugin_variant"]==key and x["raw_or_gated"]=="gated"]
            assert len(vals)==3
            means[key]=float(np.mean(vals))
        record[model]=dict(v0_means=means,router=stats,cache_hash=fingerprint(meta["files"]),
                           checkpoint_hash=meta["checkpoint_hash"])
    write(DEST/"baseline_audit.json",record)


def new_network(folder,meta,ds,cfg):
    torch.manual_seed(cfg.seed)
    p=Plugin(meta["H"],meta["target_indices"],meta,cfg=cfg).to(DEVICE)
    history=[]
    start=time.perf_counter()
    if cfg.cross_view=="anonymous":
        p.experts.load_state_dict(old_plugin(folder,meta,cfg.seed).experts.state_dict())
    else:
        fit(p.experts,ds["fit"],ds["select"],p.indices,cfg.seed,cfg,history)
    return p.eval(),history,time.perf_counter()-start


def matching_width(cfg,channels,target):
    # The only variable part is linear in the direct hidden width.
    probe=Direct(1,cfg,channels)
    slope=probe.net[0].in_features+2
    return max(1,int(np.ceil((target-count(probe))/slope-.5)) + 1)


@torch.no_grad()
def collect(p,ds,dest):
    data={}
    for s,dataset in ds.items():
        n=len(dataset)
        c=len(p.indices)
        dest.mkdir(exist_ok=True,parents=True)
        m=np.lib.format.open_memmap(dest/(s+".npy"),mode="w+",dtype="float32",shape=(n,3,p.h,c))
        bs,ys=[],[]
        i=0
        for x,b,y,o in batches(dataset,cfg=p.cfg):
            if not np.array_equal(o.numpy(),dataset.origins[i:i+len(x)]):
                raise ValueError("out of order")
            m[i:i+len(x)]=p.experts(x,b,p.indices).cpu().numpy()
            bs.append(b.cpu().numpy())
            ys.append(y.cpu().numpy())
            i+=len(x)
        m.flush()
        b,y=np.concatenate(bs),np.concatenate(ys)
        data[s]=dict(m=m,r=y-b,base=b,target=y,origins=dataset.origins)
    return data


def split_routes(p,ff,ds):
    ret={}
    for s,dataset in ds.items():
        a=dataset.meta["splits"][s]
        ret[s]=routing(p,ff[s],dataset.origins,a["start"],a["stop"],bool(p.enabled))
    return ret


def basic_scores(s,active):
    base,base_mae,mse,mae=s["rows"].mean(0)
    return dict(base_mse=base,base_mae=base_mae,plugin_mse=mse if active else base,plugin_mae=mae if active else base_mae,
                delta_mse_pct=100*(1-mse/base) if active else 0.)


def direct_run(meta,ds,cfg,target,out):
    width=matching_width(cfg,len(meta["columns"]),target)
    torch.manual_seed(cfg.seed)
    net=Direct(width,cfg,len(meta["columns"])).to(DEVICE)
    history=[]
    start=time.perf_counter()
    stamp=fingerprint(dict(config=asdict(cfg),cache=meta["files"],checkpoint=meta["checkpoint_hash"],width=width,
                           source=sha(Path("plugin.py")),trainer=sha(Path("experiment.py"))))
    receipt=out/"direct_identity.json"
    if receipt.exists():
        prior=json.loads(receipt.read_text())
        if stamp!=prior["stamp"] or sha(out/"direct.pt")!=prior["file_hash"]:
            raise ValueError("direct checkpoint identity mismatch")
        net.load_state_dict(torch.load(out/"direct.pt",map_location=DEVICE,weights_only=True)["weights"])
        net.eval()
        history,elapsed=prior["history"],prior["seconds"]
    else:
        fit(net,ConcatDataset([ds["fit"],ds["geom"]]),ds["select"],meta["target_indices"],cfg.seed,cfg,history)
        elapsed=time.perf_counter()-start
        torch.save(dict(weights=net.state_dict(),width=width,config=asdict(cfg),columns=meta["columns"]),out/"direct.pt")
        write(receipt,dict(stamp=stamp,file_hash=sha(out/"direct.pt"),history=history,seconds=elapsed))
    scores={}
    with torch.no_grad():
        for s in ("geom","select","test"):
            rows=[]
            for x,b,y,_ in batches(ds[s],cfg=cfg):
                d=net(x,b,meta["target_indices"])[:,0]
                a=(y-b).double()
                z=(y-(b+d)).double()
                rows.append(torch.stack([a.square().mean((1,2)),a.abs().mean((1,2)),z.square().mean((1,2)),z.abs().mean((1,2))],1).cpu().numpy())
            scores[s]=dict(rows=np.concatenate(rows))
        latency=sync_time(lambda:net(x,b,meta["target_indices"]))
    return scores,dict(params=count(net),width=width,history=history,seconds=elapsed,hash=tensor_hash(net),latency=latency,batch=len(x))


def trial(model,seed,code):
    folder,meta,ds=load_data(model)
    old=old_plugin(folder,meta,seed)
    base_cfg=matrix(seed)
    splits=meta["splits"]
    loc=DEST/"runs"/model/str(seed)
    loc.mkdir(parents=True,exist_ok=True)
    common=dict(dataset="ETTh1",backbone=model,H=96,L=meta["L"],seed=seed,protocol=PROTOCOL,**code,
                base_sha=meta["backbone_commit"],checkpoint_hash=meta["checkpoint_hash"],cache_hash=fingerprint(meta["files"]),
                windows={s:len(d) for s,d in ds.items()},complete_blocks={s:a["raw_length"]//96 for s,a in splits.items()})
    for family,names in [('legacy',['legacy','history96','geom_no_ood_filter','J1','J2']),
                         ('identity_cross',['identity_cross','combined']),('matched_no_identity',['matched_no_identity'])]:
        cfg=base_cfg[family]
        dest=loc/family
        dest.mkdir(exist_ok=True)
        ident=fingerprint(dict(common={k:v for k,v in common.items() if k!="code_commit"},configs={s:asdict(base_cfg[s]) for s in names},old_candidate=tensor_hash(old.experts)))
        if (dest/"receipt.json").exists():
            receipt=json.loads((dest/"receipt.json").read_text())
            if ident!=receipt["identity"] or any(sha(dest/f)!=h for f,h in receipt["files"].items()):
                raise ValueError("incompatible completed experiment "+str(dest))
            continue
        p,history,training_time=new_network(folder,meta,ds,cfg)
        trained_hash=tensor_hash(p.experts)
        d=collect(p,ds,dest/"proposals")
        candidate={s:candidate_diag(a,cfg) for s,a in d.items()}
        scores,dr=direct_run(meta,ds,cfg,count(p.experts),dest)
        rows=[]
        shared=dict(common,candidate_family=family,candidate_hash=trained_hash,train_seconds=training_time)
        for mode in ["raw","gated"]:
            enabled=bool(basic_scores(scores["select"],True)["delta_mse_pct"]>0)
            rows.append(dict(shared,variant="direct",router=None,config_hash=cfg.digest,raw_or_gated=mode,gate=enabled,
                    **basic_scores(scores["test"],mode=="raw" or enabled),params=dr["params"],direct_hash=dr["hash"],
                    train_seconds=dr["seconds"],latency=dr["latency"],status="OK",failure_reason=None))
        write(dest/"training.json",dict(candidate=history,candidate_reused=family=="legacy",direct=dr,training_seconds=training_time))
        write(dest/"candidate.json",candidate)
        for name in names:
            cfg=base_cfg[name]
            q=Plugin(96,p.indices,meta,cfg=cfg).to(DEVICE).eval()
            q.experts.load_state_dict(p.experts.state_dict())
            ff={s:features(v,cfg,p.indices).cpu().numpy() for s,v in ds.items()}
            if cfg.prototypes==4 and cfg.context_window is None:
                for key in ("centers","mean","std","cutoff","nproto"):
                    getattr(q,key).copy_(getattr(old,key))
            else:
                q.fit_router(torch.from_numpy(ff["fit"]).to(DEVICE))
            routes=split_routes(q,ff,ds)
            proto,ood=routes["geom"][:2]
            g=d["geom"]
            moments=accumulate(g["r"],g["m"],proto,ood,cfg)
            a=splits["geom"]
            block,eps=block_diagnostic(g["r"],g["m"],proto,ood,g["origins"],a["start"],a["stop"],cfg)
            banks,ridge,geom=install_geometry(q,moments,cfg,block["blocks_per_state"])
            routes=split_routes(q,ff,ds)
            if tensor_hash(q.experts)!=trained_hash:
                raise RuntimeError("candidate changed during geometry")
            out=dest/name
            out.mkdir(exist_ok=True)
            write(out/"config.json",asdict(cfg))
            write(out/"blocks.json",block)
            write(out/"geometry.json",geom)
            methods_here=methods(banks,ridge)
            if block["status"]=="OK":
                _,keep=partition(g["origins"],a["start"],a["stop"],q.h,cfg.block_size(q.h))
                matched=accumulate(g["r"],g["m"],proto,ood,cfg,np.flatnonzero(keep))
                empirical=copy.deepcopy(q)
                local_banks,_,_=install_geometry(empirical,matched,cfg,block["blocks_per_state"],eps)
                safe=local_banks["dynamic_orth"].clone()
                for j,bc in enumerate(block["blocks_per_state"]):
                    if j and (bc<cfg.min_blocks or matched[j].n<cfg.min_support):
                        safe[j]=safe[0]
                methods_here["empirical_uncertainty_geometry"]=safe.cpu().numpy()
            np.save(out/"test_states.npy",routes["test"][2])
            for record in geom.values():
                if "empirical_gain" in record:
                    record["penalized_greedy"]=record["greedy"]-record["threshold"]*record["greedy_rank"]
                    record["penalized_refined"]=record["refined"]-record["threshold"]*record["refined_rank"]
            write(out/"geometry.json",geom)
            details={}
            for method,bank in methods_here.items():
                met={s:measure(bank,routes[s][2],d[s],cfg) for s in ["geom","select","test"]}
                gate=bool(basic_scores(met["select"],True)["delta_mse_pct"]>0)
                if method=="dynamic_orth":
                    q.select(met["select"]["rows"][:,0],met["select"]["rows"][:,2],ds["select"].origins)
                raw=met["test"]
                state=routes["test"][2]
                local=np.zeros(len(state),bool) if method in ("global_orth","frozen_base","ridge") else state>0
                ranks=np.rint((bank**2).sum((2,3))).astype(int) if bank is not None and bank.ndim==4 else None
                if ranks is not None:
                    active_rank=ranks[state].sum(1)>0
                    orth=max(np.linalg.norm(u.T@u-np.eye(u.shape[1])) for z in bank for u in [np.column_stack([t[:,t.any(0)] for t in z])])
                else:
                    active_rank=np.ones(len(state),bool) if bank is not None else np.zeros(len(state),bool)
                    orth=None
                later=block["later_blocks"] if method in ('global_orth','dynamic_orth') else []
                for mode in ("raw","gated"):
                    active=mode=="raw" or gate
                    metric=basic_scores(raw,active)
                    rows.append(dict(shared,router=name,variant=method,config_hash=cfg.digest,raw_or_gated=mode,
                        gate=gate,**metric,params=count(q.experts) if bank is not None else 0,
                        local_execution=float((local&active_rank&active).mean()),ood_rate=float(routes["test"][1].mean()),
                        low_support_rate=routes["test"][3]["trigger_low_support"],ranks=ranks.tolist() if ranks is not None else None,
                        calibration_gain=float((met["geom"]["rows"][:,0]-met["geom"]["rows"][:,2]).mean())*active,
                        later_block_refit_raw_gain=np.mean([v["parent" if method=="global_orth" else "dynamic"] for v in later]) if later else None,
                        test_gain=metric["base_mse"]-metric["plugin_mse"],orth_error=orth,
                        attribution_error=raw["attribution"]*active if orth is not None else None,
                        deletion_error=raw["deletion"]*active if orth is not None else None,
                        status="OK",failure_reason=None,
                        zero_rank_rate=float((~active_rank).mean()) if ranks is not None else None,
                        global_fallback=float((state==0).mean()) if method not in ("frozen_base","global_orth","ridge") else None,
                        reason_counts=routes["test"][3]["reason_counts"] if method=="dynamic_orth" else None,
                        geometry_hash=fingerprint([cfg.digest,trained_hash,name,method]) if bank is not None else None))
                if method=="dynamic_orth":
                    gains=raw["gains"]
                    details.update(explain(q,d["test"],state,bank,gains,gate,splits["test"],cfg))
            # ETTh1 has seven full G blocks. Never report fallback as scientific performance.
            if block["status"]!="OK":
                rows.append(dict(shared,router=name,variant="empirical_uncertainty_geometry",config_hash=cfg.digest,
                     status=block["status"],failure_reason=f'{block["complete_blocks"]} full blocks < {cfg.min_blocks}'))
            rows.append(dict(shared,router=name,variant="confirmed_parent_child",config_hash=cfg.digest,
                   status="BLOCKED_INSUFFICIENT_CALIBRATION",failure_reason="No external G_confirm and final_test"))
            update=split_routes(q,ff,ds)
            write(out/"routing.json",{s:a[3] for s,a in update.items()})
            write(out/"explanation.json",details)
            q.save(out/"plugin.pt")
            loaded=Plugin.load(out/"plugin.pt",expected=meta).to(DEVICE)
            x,b,_,_=next(batches(ds["select"],cfg=cfg))
            with torch.no_grad():
                a=q(x,b)
                restored=loaded(x,b)
                for key in ("prediction","raw_components","effective_ranks","state_id","coefficients"):
                    torch.testing.assert_close(a[key],restored[key])
                torch.testing.assert_close(q(x,b,return_aux=False),a['prediction'],atol=3e-5,rtol=2e-5)
                sec=sync_time(lambda:q(x,b,return_aux=False))
            write(out/"cost.json",dict(batch=len(x),latency=sec,warmup=3,repeats=15,device=str(DEVICE),params=count(q)))
            for row in rows:
                if row.get("router")==name and row["variant"]=="dynamic_orth":
                    row["latency"]=sec
            print(model,seed,name,block["complete_blocks"],[m.n for m in moments],flush=True)
        write(dest/"rows.json",rows)
        files=[p for p in dest.rglob("*") if p.is_file() and "proposals" not in p.parts and p.name!="receipt.json"]
        write(dest/"receipt.json",dict(identity=ident,files={str(p.relative_to(dest)):sha(p) for p in files}))


def explain(p,data,state,bank,gains,gate,split,cfg):
    order=np.argsort(gains.sum(1),kind="stable")
    cases={}
    for name,i in zip(("minimum","median","maximum"),order[[0,(len(order)-1)//2,-1]]):
        v=components(bank,state[i:i+1],data["m"][i:i+1])[0,:,:,0]
        cases[name]=dict(origin=int(data["origins"][i]),state=int(state[i]),base=data["base"][i,:,0].tolist(),
                         target=data["target"][i,:,0].tolist(),raw_components=v.tolist(),actual_components=(v*gate).tolist(),
                         raw_gain=gains[i].tolist(),actual_gain=(gains[i]*gate).tolist())
    ids,inside=partition(data["origins"],split["start"],split["stop"],p.h,cfg.block_size(p.h))
    blockgain=[gains[(ids==i)&inside].mean(0) for i in np.unique(ids[inside])]
    return dict(raw_signed_gain=gains.mean(0).tolist(),fixed_deletion_gain=gains.mean(0).tolist(),
        actual_signed_gain=(gains.mean(0)*gate).tolist(),negative_fraction=(gains<0).mean(0).tolist(),
        block_negative_fraction=(np.array(blockgain)<0).mean(0).tolist(),block_gains=np.array(blockgain).tolist(),cases=cases)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--stage",choices=("audit","real"),required=True)
    parser.add_argument("--models",nargs="+",choices=MODELS,default=MODELS)
    parser.add_argument("--seeds",nargs="+",type=int,default=SEEDS)
    args=parser.parse_args()
    torch.set_num_threads(2)
    with threadpool_limits(limits=1):
        if args.stage=="audit":
            audit()
        else:
            code=source()
            for model in args.models:
                for seed in args.seeds:
                    try:
                        trial(model,seed,code)
                    except (OSError,ValueError,RuntimeError,FloatingPointError) as exc:
                        import traceback
                        status=("BLOCKED_MISSING_CACHE_OR_CHECKPOINT" if isinstance(exc,FileNotFoundError) or "checksum" in str(exc)
                                else "FAILED_NUMERICAL" if isinstance(exc,(FloatingPointError,np.linalg.LinAlgError)) else "BLOCKED_RUNTIME")
                        write(DEST/"failures"/f"{model}_{seed}.json",dict(backbone=model,seed=seed,protocol=PROTOCOL,
                            status=status,failure_reason=str(exc),trace=traceback.format_exc(),**code))
                        print(model,seed,status,str(exc),flush=True)

if __name__=="__main__":
    main()
