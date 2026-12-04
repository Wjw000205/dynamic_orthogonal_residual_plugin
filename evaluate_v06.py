"""Independent selection, partition discovery and final development scoring; never trains."""
from pathlib import Path
import time
import numpy as np
import pandas as pd
import torch

from adapt_v05 import SEEDS,read
from component_v06 import ComponentPlugin
from experiment import DEVICE,batches
from evaluate_v04 import digest
from factorial_v02 import generate
from native import sha,write
from partition_v06 import fit_partition
from train_v06 import OUT,clock,folder,losses,cache


@torch.no_grad()
def select_and_export(p,sel,ds,path):
    t=clock()
    loss=losses(p,sel)
    p.select(loss[:,0],loss[:,1],ds.tensors[3].numpy())
    p.save(path)
    restored=ComponentPlugin.load(path).to(DEVICE)
    assert restored.selection==p.selection
    return restored,clock()-t


def timing(fn):
    for _ in range(4): fn()
    values=[]
    for _ in range(12):
        t=clock();fn();values.append((clock()-t)*1000)
    return dict(median_ms=float(np.median(values)),range_ms=[min(values),max(values)],samples_ms=values)


@torch.no_grad()
def score(p,ds,mu,dest):
    t=clock();snap=p.prepare_inference();prepare=clock()-t
    rows=[];component=[];rank_stats=[];counts=[];errors={}
    def check(name,a,b):
        torch.testing.assert_close(a,b,atol=3e-5,rtol=2e-5)
        errors[name]=max(errors.get(name,0.),float((a-b).abs().max()))
    start=clock()
    for x,b,y,o in batches(ds,cfg=p.cfg):
        aux=p(x,b)
        fast=snap(x,b,return_aux=False)
        check("prepared_fast",fast,aux["prediction"])
        check("strict_fast",p(x,b,return_aux=False),fast)
        image=snap(x,b)
        for k,v in aux.items():
            if torch.is_tensor(v):
                if v.is_floating_point(): check("prepared_"+k,v,image[k])
                else: assert torch.equal(v,image[k])
            else: assert v==image[k]
        context,queries,state,*_=p.encode(x,b)
        slots,q,mask,m,coef,v,cz=p.compute(context,queries,state)
        sig=torch.linalg.svdvals(cz.transpose(-3,-2).double())
        numerical=(sig>64*torch.finfo(torch.float32).eps*sig[...,:1]).sum(-1)
        for i,slot in enumerate(slots.tolist()):
            for r in mask[:,i].sum(-1).unique().tolist():
                if r:
                    nr=numerical[:,i][mask[:,i].sum(-1)==r]
                    rank_stats.extend((slot,r,int(n)) for n in nr.flatten().tolist())
        obs=y.double()-b.double()
        u=p.union[state].double()
        uncovered=obs-u@(u.transpose(-1,-2)@obs)
        cond=torch.as_tensor(mu[len(rows):len(rows)+len(x)],device=DEVICE,dtype=torch.float64).reshape_as(obs)
        vals=[o.cpu().numpy(),obs.square().mean((1,2)).cpu().numpy(),obs.abs().mean((1,2)).cpu().numpy()]
        omitted=[]
        for mode in ("raw","gated"):
            raw=mode=="raw"
            pred=aux["raw_prediction" if raw else "prediction"].double()
            part=aux["raw_components" if raw else "components"].double()
            frame=aux["raw_geometry_columns" if raw else "geometry_columns"].double()
            coeff=aux["raw_coefficients" if raw else "coefficients"].double()
            error=y.double()-pred
            mse=error.square().mean((1,2))
            mae=error.abs().mean((1,2))
            gain=(2*obs[:,None]*part-part.square()).mean((2,3))
            delete=(error[:,None]+part).square().mean((2,3))-mse[:,None]
            check(mode+"_delete",delete,gain)
            check(mode+"_add",obs.square().mean((1,2))-mse,gain.sum(1))
            check(mode+"_sum",pred,b.double()+part.sum(1))
            check(mode+"_membership",frame@(frame.transpose(-1,-2)@part),part)
            check(mode+"_coeff",frame@coeff,part)
            gram=torch.einsum("nkhc,nlhc->nkl",part,part)
            check(mode+"_orthogonal",gram,torch.diag_embed(gram.diagonal(dim1=1,dim2=2)))
            un=uncovered if raw or p.selection["enabled"] else obs
            proj_err=frame.transpose(-1,-2)@(aux["candidate_predictions"].double()-obs[:,None])
            check(mode+"_risk_identity",mse,un.square().mean((1,2))+proj_err.square().sum((1,2,3))/(p.h*len(p.indices)))
            active=aux["raw_component_ranks" if raw else "component_ranks"]
            energy=part.square().mean((2,3))
            for slot in range(p.spec.max_components):
                component.append(dict(mode=mode,slot=slot,n=len(x),active_n=int((active[:,slot]>0).sum()),
                    output_nonzero_n=int((energy[:,slot]>0).sum()),gain_sum=float(gain[:,slot].sum()),
                    negative_n=int((gain[:,slot]<0).sum()),positive_n=int((gain[:,slot]>0).sum()),
                    deleted_sum=float(delete[:,slot].sum()),energy_sum=float(energy[:,slot].sum())))
            vals.extend([mse.cpu().numpy(),mae.cpu().numpy()])
            omitted.append([un.square().mean((1,2)),(cond-part.sum(1)).square().mean((1,2))])
            for j in state.unique().tolist():
                take=state==j
                ranks=active[take][0].tolist()
                nonzero=(energy[take]>0).sum(1)
                for actual in nonzero.unique().tolist():
                    count=int((nonzero==actual).sum())
                    counts.append(dict(mode=mode,state=j,ranks=str(ranks),structural_K=sum(r>0 for r in ranks),
                        total_R=sum(ranks),nonzero_K=actual,n=count))
        for measurements in omitted: vals.extend(t.cpu().numpy() for t in measurements)
        vals.extend(aux[k].cpu().numpy() for k in ("state_id","fallback_reason","trigger_ood","trigger_low_support"))
        rows.extend(np.stack(vals,axis=1))
    data=np.array(rows)
    names=["origin","base_mse","base_mae","raw_mse","raw_mae","gated_mse","gated_mae","raw_union_omission",
           "raw_signal_error","gated_union_omission","gated_signal_error","state","fallback","ood","low_support"]
    table=pd.DataFrame(data,columns=names)
    np.testing.assert_array_equal(table.origin,ds.tensors[3].numpy())
    table.to_csv(dest/"origin_losses.csv",index=False)
    duration=clock()-start
    x,b,*_=next(batches(ds,cfg=p.cfg))
    latency={mode:timing(fn) for mode,fn in [("strict_fast",lambda:p(x,b,return_aux=False)),
            ("prepared_fast",lambda:snap(x,b,return_aux=False)),("prepared_aux",lambda:snap(x,b))]}
    component=pd.DataFrame(component).groupby(["mode","slot"]).sum().reset_index()
    for k in ("gain_sum","deleted_sum","energy_sum"): component[k.replace("_sum","_mean")]=component[k]/component.n
    usage=pd.DataFrame(counts).groupby(["mode","state","ranks","structural_K","total_R","nonzero_K"]).n.sum().reset_index()
    rank_hist=pd.DataFrame(rank_stats,columns=["slot","component_rank","feature_rank"]).value_counts().rename("n").reset_index()
    values=table[names[1:11]].mean().to_dict()
    return dict(status="OK",**values,gate=p.gate(),selection=p.selection,dependency=p.dependency_id(),
        snapshot=snap.snapshot_id,origin_hash=digest(ds.tensors[3]),fallback_counts=table.fallback.value_counts().to_dict(),
        ood_n=int(table.ood.sum()),low_support_n=int(table.low_support.sum()),score_seconds=duration,
        prepare_seconds=prepare,latency=latency,max_errors=errors,components=component.to_dict("records"),
        usage=usage.to_dict("records"),feature_rank=rank_hist.to_dict("records"))


def main():
    results=[];traces=[];components=[];usage=[];ranks=[];compares=[];costs=[]; lineage=[]
    for seed in SEEDS:
        data=generate(4,seed,"core")[0]
        cached_select=None
        outputs={}
        for cap in (1,6):
            root=folder(seed,cap)
            if not (root/"best.pt").exists():
                results.append(dict(seed=seed,system=f"GROUP_CAP{cap}",status="BLOCKED_MISSING_BEST"))
                continue
            receipt=read(root/"receipt.json") if (root/"receipt.json").exists() else {}
            if receipt: assert sha(root/"best.pt")==receipt["best_sha"]
            saved=torch.load(root/"best.pt",map_location="cpu",weights_only=True)
            train=saved["training"];p=ComponentPlugin.restore(saved["model"]).to(DEVICE)
            if cached_select is None: cached_select=cache(p,data["select"][0])
            expected=train["sources"]["samples"]
            assert all(digest(*d[0].tensors)==expected[k] for k,d in data.items())
            sel=losses(p,cached_select)
            assert abs(sel[:,1].mean()-train["best_select"])<5e-6
            parent,export=select_and_export(p,cached_select,data["select"][0],root/"selected.pt")
            tasks=[(f"GROUP_CAP{cap}",parent,root,export,None)]
            if cap==6:
                child,search=fit_partition(parent,data["geom"][0],expected["geom"])
                dest=root/"partition"
                write(dest/"search.json",search)
                child,ct=select_and_export(child,cached_select,data["select"][0],dest/"selected.pt")
                tasks.append(("PARTITION",child,dest,ct,search))
            traces.extend(dict(seed=seed,cap=cap,**r) for r in train["trace"])
            for label,model,dest,export,search in tasks:
                result=score(model,data["test"][0],data["test"][4],dest)
                write(dest/"score.json",result)
                key=dict(seed=seed,system=label)
                for name,lst in [("components",components),("usage",usage),("feature_rank",ranks)]:
                    lst.extend(dict(**key,**v) for v in result.pop(name))
                outputs[label]=pd.read_csv(dest/"origin_losses.csv")
                costs.append(dict(**key,cache_once_per_seed_s=train["sources"]["encoding_cache_seconds"],
                    parent_best_export_s=receipt.get("atomic_export_seconds"),training_s=train["train_seconds"] if not search else 0.,
                    validation_s=train["validation_seconds"] if not search else 0.,update_count=train["steps"] if not search else 0,
                    search_s=search["seconds"] if search else 0.,selection_export_s=export,score_s=result["score_seconds"],
                    prepare_s=result["prepare_seconds"],peak_training_allocated=train["peak_gpu_allocated"] if not search else None,
                    resident_params=sum(v.numel() for v in model.parameters()),shared_params=train["shared_parameters"],
                    rotation_params=train["rotation_parameters"],updated_params=train["optimizer_participating_parameters"] if not search else 0,
                    **{k+"_ms":v["median_ms"] for k,v in result["latency"].items()}))
                lineage.append(dict(**key,source=train["sources"],best_sha=sha(root/"best.pt"),selected_sha=sha(dest/"selected.pt"),
                    source_columns=train["source_columns"],union_hash=train["union_hash"],owner=model.owner.tolist(),
                    initial_shared=train["initial_shared"],order=train["batch_order"],selection=result["selection"],
                    parent_selection=search["parent_selection"] if search else None,state_updates=train["state_updates"]))
                results.append(dict(**key,best_epoch=train["best_epoch"],**{k:v for k,v in result.items() if k not in ("latency","selection","max_errors")}))
            print(seed,cap,"scored",flush=True)
        for a,b in [("GROUP_CAP1","GROUP_CAP6"),("GROUP_CAP6","PARTITION")]:
            if a not in outputs or b not in outputs: continue
            x,y=outputs[a],outputs[b]
            np.testing.assert_array_equal(x.origin,y.origin)
            np.testing.assert_array_equal(x.state,y.state)
            for k in ("raw_mse","raw_mae","gated_mse","gated_mae"):
                compares.append(dict(seed=seed,parent=a,child=b,metric=k,reduction=float((x[k]-y[k]).mean())))
    for name,values in [("results",results),("training_curves",traces),("component_metrics",components),("state_usage",usage),
        ("feature_rank",ranks),("paired_effects",compares),("costs",costs)]:
        pd.DataFrame(values).to_csv(OUT/(name+".csv"),index=False)
    write(OUT/"lineage.json",lineage)


if __name__=="__main__":
    main()
