"""Full-origin frame checks. Operate on actual Plugin outputs, using labels only after prediction."""
import numpy as np
import torch
from experiment import batches
from evaluate_v04 import digest

HEAD_NAMES=("local","long","cross")
ATOL,RTOL=3e-5,2e-5


def discrepancy(actual,target,scale=None):
    """Return worst absolute/Frobenius and sample-relative Frobenius errors."""
    torch.testing.assert_close(actual,target,atol=ATOL,rtol=RTOL)
    n=len(actual)
    diff=(actual-target).reshape(n,-1)
    norms=diff.norm(dim=1)
    if scale is None:
        scale=target.reshape(n,-1).norm(dim=1)
    valid=scale>0
    return dict(max_abs=float(diff.abs().max()),max_norm=float(norms.max()),
                max_relative_norm=float((norms[valid]/scale[valid]).max()) if valid.any() else None,
                zero_scale=int((~valid).sum()))


@torch.no_grad()
def outputs(p,ds):
    snap=p.prepare_inference()
    chunks={}
    parity={}
    for x,b,y,o in batches(ds,cfg=p.cfg):
        out=p(x,b)
        image=snap(x,b)
        for key,value in out.items():
            if torch.is_tensor(value):
                if value.is_floating_point():
                    torch.testing.assert_close(value,image[key],atol=ATOL,rtol=RTOL)
                    parity[key]=max(parity.get(key,0.),float((value-image[key]).abs().max()))
                else:
                    assert torch.equal(value,image[key]),key
                chunks.setdefault(key,[]).append(value.detach().cpu())
            else:
                assert value==image[key],key
        a=p(x,b,return_aux=False)
        z=snap(x,b,return_aux=False)
        for label,left,right in [("fast_audit_prepared",a,z),("fast_full",a,out["prediction"])]:
            torch.testing.assert_close(left,right,atol=ATOL,rtol=RTOL)
            parity[label]=max(parity.get(label,0.),float((left-right).abs().max()))
        chunks.setdefault("raw_mask",[]).append(p.mask[out["state_id"]].cpu())
        chunks.setdefault("origins",[]).append(o.cpu())
        chunks.setdefault("y",[]).append(y.cpu())
    a={k:torch.cat(v) for k,v in chunks.items()}
    assert torch.equal(a["origins"],ds.tensors[3])
    return a,dict(n=len(ds),origin_hash=digest(a["origins"]),continuous=parity,
                  exact_discrete=True,snapshot_id=snap.snapshot_id,selection_id=p.selection["id"])


def analyze(out,mu,mode):
    raw=mode=="raw"
    q=out["raw_geometry_columns" if raw else "geometry_columns"].double()
    coef=out["raw_coefficients" if raw else "coefficients"].double()
    parts=out["raw_components" if raw else "components"].double()
    pred=out["raw_prediction" if raw else "prediction"].double()
    mask=out["raw_mask" if raw else "coefficient_mask"]
    base=out["base_prediction"].double()
    r=out["y"].double()-base
    m=out["candidate_predictions"].double()
    mu=torch.as_tensor(mu,dtype=torch.float64).reshape_as(r)
    n,k,h,d=parts.shape
    rank=mask.sum(-1)
    active=rank>0
    count=active.sum(1)
    joint=q.transpose(1,2).reshape(n,h,-1)
    joint_mask=mask.flatten(1)
    full_p=joint@joint.transpose(-1,-2)
    pt=q.transpose(-1,-2)
    proj_r=q@(pt@r[:,None])
    proj_mu=q@(pt@mu[:,None])
    perp=(torch.eye(h,dtype=r.dtype)-full_p)@r
    checks={}
    keep=count>0
    checks["gram"]=dict(vacuous=int((~keep).sum()),rank_zero=int((rank==0).sum()))
    if keep.any():
        valid_joint=joint[keep]
        # Inactive pairs cancel exactly; only effective columns have diagonal ones.
        checks["gram"].update(discrepancy(valid_joint.transpose(1,2)@valid_joint,torch.diag_embed(joint_mask[keep].double())))
    checks["residual_decomposition"]=discrepancy(proj_r.sum(1)+perp,r)
    checks["sum_prediction"]=discrepancy(base+parts.sum(1),pred)
    checks["coefficient_reconstruction"]=discrepancy(q@coef,parts)
    checks["assigned_projection"]=discrepancy(q@(pt@m),parts)
    checks["membership"]=discrepancy(q@(pt@parts),parts)
    checks["cross"]={}
    for a in range(k):
        for b in range(k):
            if a==b: continue
            projection=q[:,b]@(pt[:,b]@parts[:,a])
            energy=parts[:,a].flatten(1).norm(dim=1)
            dot=(parts[:,a]*parts[:,b]).sum((1,2))
            checks["cross"][f"{a}_to_{b}"]=dict(
                leakage=discrepancy(projection,torch.zeros_like(projection),energy),
                inner_product=discrepancy(dot,torch.zeros_like(dot),energy*parts[:,b].flatten(1).norm(dim=1)))
    err=out["y"].double()-pred
    base_loss=r.square().mean((1,2))
    loss=err.square().mean((1,2))
    gain=(2*r[:,None]*parts-parts.square()).mean((2,3))
    deletion=(err[:,None]+parts).square().mean((2,3))-loss[:,None]
    checks["signed_additivity"]=discrepancy(gain.sum(1),base_loss-loss,base_loss)
    checks["fixed_deletion"]=discrepancy(deletion,gain,base_loss)
    space_err=(proj_r-parts).square().mean((2,3))
    coeff_obs=(pt@(m-r[:,None])).square().sum((2,3))/(h*d)
    checks["loss_space_coeff"]=discrepancy(space_err,coeff_obs)
    checks["raw_or_executed_mse_identity"]=discrepancy(perp.square().mean((1,2))+space_err.sum(1),loss)
    signal_err=(mu-parts.sum(1)).square().mean((1,2))
    omission=(mu-proj_mu.sum(1)).square().mean((1,2))
    coeff_mu=(proj_mu-parts).square().mean((2,3))
    noise=(r-mu).square().mean((1,2))
    cross=(2*(r-mu)*(mu-parts.sum(1))).mean((1,2))
    checks["signal_decomposition"]=discrepancy(omission+coeff_mu.sum(1),signal_err)
    checks["observed_mse_decomposition"]=discrepancy(noise+signal_err+cross,loss)
    system=dict(mse=float(loss.mean()),mae=float(err.abs().mean()),base_mse=float(base_loss.mean()),
                base_mae=float(r.abs().mean()),gain=float((base_loss-loss).mean()),
                relative_improvement_pct=float(100*(base_loss-loss).mean()/base_loss.mean()),
                space_omission=float(omission.mean()),coefficient_error=float(coeff_mu.sum(1).mean()),
                plugin_signal_error=float(signal_err.mean()),noise=float(noise.mean()),noise_cross=float(cross.mean()),
                observed_perp=float(perp.square().mean()),space_loss=float(space_err.mean()),
                candidate_mean_signal_error=float((m-mu[:,None]).square().mean()),
                active_heads_histogram=torch.bincount(count,minlength=4).tolist(),n=n,
                rank_id=digest(rank),route_id=digest(out["state_id"]),zero_energy_n=int((parts.flatten(1).norm(dim=1)==0).sum()))
    system["active_heads_fraction"]=[v/n for v in system["active_heads_histogram"]]
    for key in ("ood","low_support","zero_rank"):
        system["trigger_"+key+"_fraction"]=float(out["trigger_"+key].double().mean())
    system["local_execution_fraction"]=float(((out["state_id"]>0)&(count>0)).double().mean())
    system["global_execution_fraction"]=float(((out["state_id"]==0)&(count>0)).double().mean())
    branches=[]
    for i,name in enumerate(HEAD_NAMES):
        v=active[:,i]
        branches.append(dict(head=name,active_n=int(v.sum()),inactive_n=int((~v).sum()),
            observed_projected_error=float(space_err[:,i].mean()),mu_coefficient_error=float(coeff_mu[:,i].mean()),
            correction_energy=float(parts[:,i].square().mean()),signed_gain=float(gain[:,i].mean()),
            deletion_contribution=float(deletion[:,i].mean()),signed_gain_if_active=float(gain[v,i].mean()) if v.any() else None,
            positive_n=int((v&(gain[:,i]>0)).sum()),negative_n=int((v&(gain[:,i]<0)).sum()),
            active_zero_gain_n=int((v&(gain[:,i]==0)).sum())))
    groups=[]
    for state in out["state_id"].unique().tolist():
        take=out["state_id"]==state
        ranks=rank[take][0]
        assert (rank[take]==ranks).all()
        groups.append(dict(state=state,n=int(take.sum()),fraction=float(take.double().mean()),ranks=ranks.tolist(),
                     active_heads=int((ranks>0).sum()),support=int(out["support"][take][0]),
                     reasons=torch.bincount(out["fallback_reason"][take],minlength=4).tolist(),
                     ood_n=int(out["trigger_ood"][take].sum()),low_n=int(out["trigger_low_support"][take].sum()),
                     zero_rank_n=int(out["trigger_zero_rank"][take].sum())))
    examples=[]
    for g in groups:
        j=torch.where(out["state_id"]==g["state"])[0][0]
        examples.append(dict(state=g["state"],origin=int(out["origins"][j]),ranks=g["ranks"],
              residual=r[j,:,0].tolist(),targets=proj_r[j,:,:,0].tolist(),parts=parts[j,:,:,0].tolist(),
              perp=perp[j,:,0].tolist(),base=base[j,:,0].tolist(),prediction=pred[j,:,0].tolist()))
    return system,branches,groups,checks,examples


def fixture_report():
    import copy
    from torch.utils.data import TensorDataset
    from factorial_v02 import generate
    from adapt_v05 import OUT,run_dir,GROUPS
    from experiment import DEVICE
    from plugin import Plugin
    from native import write
    ds,_,_,_,mu=generate(4,2027,"core")[0]["test"]
    small=TensorDataset(*(t[:32] for t in ds.tensors))
    source=Plugin.load(run_dir(2027,"scalar")/(GROUPS[1]+".pt")).to(DEVICE)
    report={}
    for case in ("off","zero","ood","low"):
        p=copy.deepcopy(source)
        if case=="zero":
            p.q.zero_()
            p.mask.zero_()
        elif case=="ood":
            p.cutoff.fill_(-1)
        elif case=="low":
            p.cutoff.fill_(1e20)
            p.support[1:].zero_()
        p.mark_ready("implementation_fixture_"+case)
        p.select([1.],[1. if case=="off" else .5],[0])
        out,parity=outputs(p,small)
        if case in ("low","ood"):
            assert (out["state_id"]==0).all()
            assert out["trigger_low_support" if case=="low" else "trigger_ood"].all()
        if case=="off":
            assert out["raw_components"].any() and not out["components"].any()
            assert torch.equal(out["prediction"],out["base_prediction"])
        if case=="zero":
            assert not out["raw_mask"].any()
        metrics={}
        for mode in ("raw","gated"):
            s,_,_,c,_=analyze(out,mu[:32],mode)
            if case=="zero" or (case=="off" and mode=="gated"):
                assert c["gram"]["vacuous"]==32
            metrics[mode]=dict(checks=c,active=s["active_heads_histogram"],zero_energy=s["zero_energy_n"])
        report[case]=dict(role="implementation_fixture_only",parity=parity,**metrics)
    write(OUT/"fixture_checks.json",report)


if __name__=="__main__":
    fixture_report()
