"""Training-only probes on the three archived fixed CAP6 predictors. No retained updates."""
import copy
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from adapt_v05 import SEEDS, read
from component_v06 import ComponentPlugin
from evaluate_v04 import digest
from experiment import DEVICE, batches
from factorial_v02 import generate
from native import sha, write
from plugin import stats
from train_v06 import cache

OUT = Path("reports_independence")
FRESH = 619872019


def baseline(seed):
    path = Path(f"reports_coefficient_fix/runs/{seed}/fixed/selected.pt")
    receipt = read(path.with_name("selection.json"))
    assert sha(path) == receipt["selected_sha"]
    p = ComponentPlugin.load(path).to(DEVICE)
    assert p.selection == receipt["selection"] and not any(a.any() for a in p.rotations)
    p.rotations.requires_grad_(False)
    return p, path


def coverage(p, data):
    ds, _, _, _, mu = data
    rows, errors = [], {}
    def compare(name, a, b):
        torch.testing.assert_close(a,b,atol=3e-5,rtol=2e-5)
        err = (a-b).abs().max().item()
        ref = max(a.abs().max().item(),b.abs().max().item())
        stats_row = errors.setdefault(name,dict(max_abs=0.,max_reference=0.))
        stats_row["max_abs"] = max(stats_row["max_abs"],err)
        stats_row["max_reference"] = max(stats_row["max_reference"],ref)
    with torch.no_grad():
        for x,b,y,origin in batches(ds,cfg=p.cfg):
            aux = p(x,b)
            q=aux["raw_geometry_columns"].double()
            mask=aux["raw_basis_mask"]
            v=aux["raw_components"].double()
            a=aux["raw_coefficients"].double()
            obs=y.double()-b.double()
            u=p.union[aux["state_id"]].double()
            compare("within_gram",q.mT@q,torch.diag_embed(mask.double()))
            flat=q.transpose(1,2).flatten(2)
            gram=flat.mT@flat
            compare("cross_gram",gram,torch.diag_embed(mask.flatten(1).double()))
            compare("membership",v,q@(q.mT@v))
            compare("coefficients",v,q@a)
            compare("raw_sum",aux["raw_prediction"].double(),b.double()+v.sum(1))
            for label,target in (("observed",obs),("signal",torch.as_tensor(mu[origin],device=DEVICE).reshape_as(obs))):
                projected=q@(q.mT@target[:,None])
                omitted=target-u@(u.mT@target)
                mse=(target-v.sum(1)).square().mean((1,2))
                outside=omitted.square().mean((1,2))
                inside=projected.square().mean((2,3))
                loss=(projected-v).square().mean((2,3))
                compare(label+"_identity",mse,outside+loss.sum(1))
                energy=target.square().mean((1,2))
                compare(label+"_energy",energy,outside+inside.sum(1))
                for slot in range(p.spec.max_components):
                    for key,values in dict(energy=energy,outside=outside,inside=inside.sum(1),
                                target_energy=inside[:,slot],prediction_error=loss[:,slot],
                                gain=inside[:,slot]-loss[:,slot],raw=mse,
                                gated=(target-aux["components"].double().sum(1)).square().mean((1,2))).items():
                        rows.append((label,slot,key,float(values.sum())))
    table=pd.DataFrame(rows,columns=["target","slot","metric","total"])
    table=table.groupby(["target","slot","metric"]).total.sum().unstack()/len(ds)
    table["outside_fraction"]=table.outside/table.energy
    for values in errors.values():
        # A unit norm is the natural reference for Gram tests even for zero off-diagonals.
        ref=values["max_reference"]
        values["normalized_max_abs"]=values["max_abs"]/ref if ref else None
    return table.reset_index(),errors


def collision(p):
    x=torch.zeros(2,96,4,device=DEVICE)
    x[0,:,1]=x.new_tensor([1,0,3,0]).repeat(24)
    x[1,:,1]=x.new_tensor([0,3,0,1]).repeat(24)
    b=x.new_full((2,16,1),-1)
    results=[]
    with torch.no_grad():
        ctx,query,state,*_=p.encode(x,b)
        pred=p(x,b)["raw_prediction"]
        for key,val in (("stats",stats(x)),("ctx",ctx),("query",query),("state",state),("raw",pred)):
            results.append(dict(field=key,bit_equal=torch.equal(val[0],val[1]),
                                max_abs=float((val[0]-val[1]).abs().max())))
    # The actual core generator reads the *mean* of this channel, the probe reads its last value.
    return dict(fields=results,last=x[:,-1,1].tolist(),core_channel_mean=x[:,:,1].mean(1).tolist(),
                identical_B=torch.equal(b[0],b[1]),direction=digest(p.union[int(state[0]),:,0]))


def component_losses(p,batch):
    ctx,query,state,b,y=batch
    slots,q,_,m,_,v,_=p.compute(ctx,query,state)
    error=q.mT@(m-(y-b)[:,None])
    losses=error.square().sum((0,2,3))/(y.numel())
    energy=(q.mT@(y-b)[:,None]).square().sum((0,2,3))/y.numel()
    return slots,losses,v,energy


def gradients(p,packed):
    groups=[("mixed",-1,i,ids) for i,ids in enumerate(torch.arange(256,device=DEVICE).split(64))]
    for state in packed[2].unique().tolist():
        ids=(packed[2]==state).nonzero().flatten()[:128]
        groups.extend(("by_state",state,i,b) for i,b in enumerate(ids.split(64)))
    pairs,impact,norms=[],[],[]
    for scope,state,i,ids in groups:
        key=dict(scope=scope,state=state,batch=i,n=len(ids))
        batch=tuple(v[ids] for v in packed)
        slots,losses,v,energy=component_losses(p,batch)
        params=list(p.predictor.parameters())
        grads=[torch.autograd.grad(loss,params,retain_graph=True) for loss in losses.unbind()]
        flat=torch.stack([torch.cat([v.flatten() for v in g]).double() for g in grads])
        lengths=flat.norm(dim=1)
        total=flat.sum(0)
        for k,slot in enumerate(slots.tolist()):
            norms.append(dict(**key,slot=slot,energy=float(energy[k]),norm=float(lengths[k]),
                norm_share=float(lengths[k]/lengths.sum()) if lengths.sum()>0 else None,
                projection_share=float(flat[k]@total/total.square().sum()) if total.norm()>0 else None))
            for l in range(k):
                denom=lengths[k]*lengths[l]
                pairs.append(dict(**key,k=slot,l=int(slots[l]),cos=float(flat[k]@flat[l]/denom) if denom>0 else None))
            # Plain SGD isolates the direction of this single component gradient.
            candidate=copy.deepcopy(p)
            with torch.no_grad():
                for param,g in zip(candidate.predictor.parameters(),grads[k]):
                    param.add_(g,alpha=-.001)
                _,updated,after,_=component_losses(candidate,batch)
                for l,s in enumerate(slots.tolist()):
                    diff=after[:,l]-v[:,l]
                    impact.append(dict(**key,updated_slot=slot,measured_slot=s,
                        loss_before=float(losses[l]),loss_after=float(updated[l]),
                        loss_change=float(updated[l]-losses[l]),output_rms_change=float(diff.square().mean().sqrt())))
    return norms,pairs,impact


def main():
    names=("coverage","gradient_norms","gradient_pairs","one_step")
    tables={k:[] for k in names}
    checks=[]
    for seed in SEEDS:
        p,path=baseline(seed)
        data=generate(4,seed,"core")[0]["fit"]
        ds=data[0]
        packed=cache(p,ds)
        cov,errors=coverage(p,data)
        norms,pairs,impact=gradients(p,packed)
        for name,frame in zip(names,(cov,norms,pairs,impact)):
            tables[name].append(pd.DataFrame(frame).assign(seed=seed))
        checks.append(dict(seed=seed,checkpoint=str(path),sha=sha(path),selection=p.selection["id"],
                           fit_sha=digest(*ds.tensors),encoded_sha=digest(*packed),config=p.cfg.digest,
                           geometry=errors,collision=collision(p)))
    OUT.mkdir(exist_ok=True)
    for name,frames in tables.items():
        pd.concat(frames,ignore_index=True).to_csv(OUT/(name+".csv"),index=False)
    write(OUT/"diagnostics.json",dict(head=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
          split="P_fit only",code_sha=sha(Path(__file__)),checks=checks))
    print(pd.concat(tables["gradient_pairs"]).cos.describe())


if __name__=="__main__":
    main()
