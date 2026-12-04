"""Post-hoc geometry diagnosis of frozen CAP6 systems on all observed core origins."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import torch

from component_v06 import ComponentPlugin
from factorial_v02 import generate
from evaluate_v04 import digest
from native import sha,write

ROOT=Path("reports_v06")
OUT=Path("reports_v06_diagnostics")
NAMES=("recent target history","early target history","role2 history","role3 history")


def energy(v):
    return np.square(v).mean(axis=-1)


def projected(q,v):
    return (q @ (q.swapaxes(-2,-1) @ v[:,None,:,None]))[...,0]


def maximum(v):
    return float(np.abs(v).max(initial=0))


@torch.no_grad()
def check(seed,device):
    path=ROOT/"runs"/str(seed)/"GROUP_CAP6/selected.pt"
    model=ComponentPlugin.load(path).to(device).eval()
    data,axes=generate(4,seed,"core")
    ds,state,_,_,mu=data["test"]
    assert model.gate()
    xx,bb,yy,origins=ds.tensors
    collected={k:[] for k in ("raw_geometry_columns","raw_components","raw_coefficients","prediction","state_id")}
    for x,b in zip(xx.split(64),bb.split(64)):
        out=model(x.to(device),b.to(device))
        for key,items in collected.items(): items.append(out[key].cpu())
    vals={k:torch.cat(v).numpy() for k,v in collected.items()}
    q=vals["raw_geometry_columns"].astype(float)
    v=vals["raw_components"].astype(float)[...,0]
    route=vals["state_id"]
    b=bb.numpy().astype(float)[...,0]; y=yy.numpy().astype(float)[...,0]
    r=y-b
    pred=vals["prediction"].astype(float)[...,0]
    mu=np.asarray(mu,dtype=float)
    noise=r-mu
    # Build complement independently from the archived, unrotated union.
    u=model.union.cpu().double().numpy()[route]
    P=u@u.transpose(0,2,1)
    eye=np.eye(model.h)
    rperp=((eye-P)@r[:,:,None])[...,0]
    mperp=((eye-P)@mu[:,:,None])[...,0]
    proj_r=projected(q,r)
    proj_mu=projected(q,mu)
    proj_noise=projected(q,noise)
    root=model.union[0].cpu().double().numpy()
    root_perp=mu@(eye-root@root.T)
    signal=energy(mu)
    residual=energy(r)
    omit=energy(mperp)
    coeff=energy(v-proj_mu)
    in_obs=energy(v-proj_r)
    noise_cross=2*(noise*(mu-v.sum(1))).mean(1)
    unit=((q@q.transpose(0,1,3,2)).sum(1))
    gram=np.einsum("nkh,nlh->nkl",proj_r,proj_r)
    ii=np.arange(v.shape[1])
    gram[:,ii,ii]=0
    # Independent check against the committed, per-origin GPU scores.
    archive=pd.read_csv(path.parent/"origin_losses.csv")
    np.testing.assert_array_equal(archive.origin,origins.numpy())
    np.testing.assert_array_equal(archive.state,route)
    replay_error=maximum(energy(pred-y)-archive.raw_mse.to_numpy())
    print(seed,device,"per-origin archive deviation",replay_error)
    assert replay_error<5e-6
    checks=dict(projector_coverage=maximum(P-unit),residual_reconstruction=maximum(proj_r.sum(1)+rperp-r),
                residual_energy=maximum(residual-energy(proj_r).sum(1)-energy(rperp)),
                cross_target_inner_product=maximum(gram),output_membership=maximum((q@(q.transpose(0,1,3,2)@v[:,:,:,None]))[...,0]-v),
                forecast_sum=maximum(pred-b-v.sum(1)),prediction_risk_decomposition=maximum(energy(y-pred)-energy(rperp)-in_obs.sum(1)),
                signal_decomposition=maximum(energy(mu-v.sum(1))-omit-coeff.sum(1)),
                noise_decomposition=maximum(energy(y-pred)-energy(noise)-energy(mu-v.sum(1))-noise_cross))
    assert max(checks.values())<3e-5,checks
    dirs=[];states=[]
    for j in np.unique(route):
        for truth in np.unique(state[route==j]):
            sel=(route==j)&(state==truth)
            k0=np.flatnonzero(sel)[0]
            true=axes[:,4*truth:4*truth+4]
            basis=q[k0]
            # Each entry measures the fraction of a true unit direction in that slot.
            allocation=np.square(basis.transpose(0,2,1)@true).sum(1).T
            covered=allocation.sum(-1)
            fractions=allocation/covered[:,None]
            singular=np.linalg.svd(u[k0].T@true,compute_uv=False)
            for d,shares in enumerate(fractions):
                dirs.append(dict(seed=seed,route=int(j),true_state=int(truth),origins=int(sel.sum()),axis=d,
                         role=NAMES[d],covered=covered[d],top_slot=int(shares.argmax()),
                         top_share=float(shares.max()),effective_slots=1/np.square(shares).sum(),
                         **{f"slot_{k}":float(s) for k,s in enumerate(shares)}))
            states.append(dict(seed=seed,route=int(j),true_state=int(truth),origins=int(sel.sum()),
                     true_rank4_overlap=np.square(singular).mean(),
                     largest_angle_degrees=float(np.rad2deg(np.arccos(np.clip(singular.min(),0,1)))),
                     oracle_signal_coverage=1-omit[sel].sum()/signal[sel].sum()))
    metrics=dict(seed=seed,n=len(r),observed_energy=residual.mean(),observed_omission=energy(rperp).mean(),
                 signal_energy=signal.mean(),signal_omission=omit.mean(),root_omission=energy(root_perp).mean(),
                 observed_inside_error=in_obs.sum(1).mean(),signal_inside_error=coeff.sum(1).mean(),
                 plugin_mse=energy(y-pred).mean(),signal_error=energy(mu-v.sum(1)).mean(),
                 noise=energy(noise).mean(),noise_outside=energy(noise-proj_noise.sum(1)).mean(),
                 noise_cross=noise_cross.mean(),source_sha=sha(path),origin_sha=digest(origins))
    branches=[]
    for k in np.flatnonzero(np.any(q!=0,axis=(0,2,3))):
        true=energy(proj_mu[:,k]);error=coeff[:,k]
        gain=(2*r*v[:,k]-v[:,k]**2).mean(1)
        branches.append(dict(seed=seed,slot=int(k),n=len(r),signal_target_energy=true.mean(),
             signal_prediction_error=error.mean(),signal_skill=1-error.sum()/true.sum() if true.sum() else None,
             observed_gain=gain.mean(),negative_n=int((gain<0).sum())))
    return metrics,checks,dirs,states,branches


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("This archive parity diagnostic requires the original CUDA execution path.")
    torch.set_num_threads(1)
    OUT.mkdir(exist_ok=True)
    rows=[];checks={};directions=[];states=[];branches=[]
    for seed in (2027,2028,2029):
        r,c,d,s,b=check(seed,"cuda")
        rows.append(r);checks[str(seed)]=c
        directions.extend(d);states.extend(s);branches.extend(b)
    for key,items in [("energy",rows),("direction_allocation",directions),("true_subspace",states),("branch_fit",branches)]:
        pd.DataFrame(items).to_csv(OUT/(key+".csv"),index=False)
    write(OUT/"checks.json",checks)
    df=pd.DataFrame(rows);d=pd.DataFrame(directions);s=pd.DataFrame(states);b=pd.DataFrame(branches)
    weighted=lambda frame,col: float(np.average(frame[col],weights=frame.origins))
    summary=dict(observed_coverage=1-df.observed_omission.sum()/df.observed_energy.sum(),
        signal_coverage=1-df.signal_omission.sum()/df.signal_energy.sum(),
        root_signal_coverage=1-df.root_omission.sum()/df.signal_energy.sum(),
        true_rank4_overlap=weighted(s,"true_rank4_overlap"),worst_cell_angle=s.largest_angle_degrees.max(),
        true_axis_top_share=weighted(d,"top_share"),effective_slots=weighted(d,"effective_slots"),
        top_share_by_role={role:weighted(g,"top_share") for role,g in d.groupby("role")},
        effective_slots_by_role={role:weighted(g,"effective_slots") for role,g in d.groupby("role")},
        signal_error_inside_fraction=df.signal_inside_error.sum()/df.signal_error.sum(),
        observed_negative_slots=int(b.negative_n.sum()),active_slot_observations=int(b.n.sum()),
        slot_skill={str(int(slot)):1-g.signal_prediction_error.sum()/g.signal_target_energy.sum() for slot,g in b.groupby("slot")},
        max_errors={k:max(v[k] for v in checks.values()) for k in next(iter(checks.values()))})
    write(OUT/"summary.json",summary)
    print(json.dumps(summary,indent=2))
    print(df.select_dtypes("number").mean().to_string())


if __name__=="__main__":
    main()
