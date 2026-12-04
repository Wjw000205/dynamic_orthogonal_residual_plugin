"""Replay the original stable trajectory; measure risk and gradients at fixed weights.
No gate-period or suffix labels are used. All diagnostic controls are post hoc.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import torch

from native import sha,write
from native_oci_v2 import windows,model_path
from oci_runtime import Bank,Model
from train_weather_stability import ROOT,CASE,PLAN,regressor,activate,select_rows,DEVICE,read,risks

OUT=ROOT/"epoch0"


def measure(net,dataset,origins,names,split,seed,epoch):
    """Gradient of the full coefficient risk, not the average of minibatch cosines."""
    n=len(origins)
    net.eval()
    net.zero_grad(set_to_none=True)
    frames=[]
    aggregate={}
    for ix in torch.arange(n,device=DEVICE).split(16):
        x,b,y,g=select_rows(dataset,ix)
        aux=net(x,b,g,"aux")
        pred=aux["final_coefficients"]
        target=g.columns().mT@(y-b)
        ((pred-target).square().sum()/(n*b.size(1)*b.size(2))).backward()
        with torch.no_grad():
            a0=aux["raw_initial_coefficients"].double()
            a=pred.double()
            u=g.columns().double()
            error=u.mT@(y.double()-b.double())-a0
            delta=a-a0
            radial=aux["raw_radial_update"].double()
            tangential=aux["raw_tangential_update"].double()
            if epoch==0:
                assert torch.count_nonzero(delta)==0
            h=b.size(1)
            sq=lambda v:v.square().sum(1)/h
            inner=lambda d:(error*d).sum(1)/h
            metrics=dict(energy=sq(delta),inner=inner(delta),gain=2*inner(delta)-sq(delta),
                         anchor_error=sq(error),coef_error=sq(error-delta),
                         radial_energy=sq(radial),radial_inner=inner(radial),
                         tangent_energy=sq(tangential),tangent_inner=inner(tangential),
                         mse=(aux["prediction"].double()-y).square().mean(1))
            torch.testing.assert_close(metrics["gain"],metrics["anchor_error"]-metrics["coef_error"],rtol=1e-9,atol=1e-12)
            for k,v in metrics.items():
                aggregate[k]=aggregate.get(k,0)+v.sum(0)
            frames.append(pd.DataFrame({k:v.mean(1).cpu().numpy() for k,v in metrics.items()}).assign(
                origin=origins[ix].cpu().numpy(),seed=seed,epoch=epoch,split=split))
    per_channel=pd.DataFrame({k:(v/n).cpu().numpy() for k,v in aggregate.items()}).assign(
        channel=list(net.spec.targets),seed=seed,epoch=epoch,split=split)
    grad=torch.cat([(p.grad if p.grad is not None else torch.zeros_like(p)).detach().flatten().clone()
                    for _,p in names]).double()
    return pd.concat(frames),per_channel,grad


def compare_gradients(fit,sel,names,seed,epoch):
    labels=[]
    for k,p in names:
        branch=k.split(".")[3] if k.startswith("structured.blocks.") else "radial"
        labels.extend([branch]*p.numel())
    rows=[]
    for branch in ["all",*sorted(set(labels))]:
        mask=torch.ones(len(labels),dtype=torch.bool,device=DEVICE) if branch=="all" else torch.tensor(
            [l==branch for l in labels],device=DEVICE)
        a,b=fit[mask],sel[mask]
        dot=(a*b).sum().item()
        den=(a.norm()*b.norm()).item()
        rows.append(dict(seed=seed,epoch=epoch,branch=branch,fit_norm=a.norm().item(),
                         select_norm=b.norm().item(),dot=dot,cosine=dot/den if den else None))
    return rows


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    bankp=Path("reports_oci_v2/banks")/(CASE+".pt")
    bank=Bank.load(bankp).to(DEVICE)
    cache=Path("reports")/CASE/"cache"
    meta=read(cache/"manifest.json")
    data={s:windows(cache,meta,s,n,bank) for s,n in (("fit",384),("select",256))}
    frames,channels,grads,early=[],[],[],[]
    receipts=[]
    for seed in PLAN["seeds"]:
        source=model_path(CASE,seed,"initial") if seed==2027 else ROOT/"runs"/str(seed)/"initial.pt"
        rpath=ROOT/"runs"/str(seed)/"stable_full.json"
        rec=read(rpath)
        assert all(rec["sources"][k]==sha(path) for k,path in (("trainer","train_weather_stability.py"),("bank",bankp),
                   ("parent",source),("stable_code","oci_stable.py"),("runtime","oci_runtime.py")))
        net=activate(regressor(Model.load(source).to(DEVICE),"stable_full",seed),"role_full")
        net.enabled.fill_(True)
        names=[(k,p) for k,p in net.named_parameters() if p.requires_grad]
        opt=torch.optim.AdamW([p for _,p in names],lr=.001,weight_decay=.0001)
        rng=torch.Generator().manual_seed(seed+9191)
        max_fit=max_sel=0.
        for epoch in range(7):
            if epoch:
                net.train()
                losses=[]
                for step,ix in enumerate(torch.randperm(384,generator=rng).to(DEVICE).split(16),1):
                    x,b,y,g=select_rows(data["fit"][0],ix)
                    a=net(x,b,g,"coefficients")
                    loss=(a-g.columns().mT@(y-b)).square().sum()/b.numel()
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    opt.step()
                    losses.append(loss.item())
                    if epoch==1 and step in (1,2,4,8,12,16,20):
                        val=risks(net.eval(),data["select"][0])[:,0].mean()
                        early.append(dict(seed=seed,step=step,select=val,select_minus_anchor=val-rec["trace"][0]["select"]))
                        net.train()
                max_fit=max(max_fit,abs(np.mean(losses)-rec["trace"][epoch]["fit"]))
            grad={}
            for split,(d,o) in data.items():
                frame,chan,grad[split]=measure(net,d,o,names,split,seed,epoch)
                frames.append(frame)
                channels.append(chan)
                if split=="select":
                    max_sel=max(max_sel,abs(frame.mse.mean()-rec["trace"][epoch]["select"]))
            grads+=compare_gradients(grad["fit"],grad["select"],names,seed,epoch)
        assert max_fit<2e-7 and max_sel<2e-7,(seed,max_fit,max_sel)
        receipts.append(dict(seed=seed,receipt_sha=sha(rpath),parent_sha=sha(source),max_fit_diff=max_fit,max_select_diff=max_sel))
        print(seed,max_fit,max_sel,flush=True)
    df=pd.concat(frames,ignore_index=True)
    df.to_csv(OUT/"origins.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    pd.concat(channels,ignore_index=True).to_csv(OUT/"channels.csv",index=False)
    summary=df.groupby(["seed","epoch","split"]).mean(numeric_only=True).drop(columns="origin")
    summary["update_rms"] = np.sqrt(summary.energy)
    summary["fraction_target_rms"]=summary.update_rms/np.sqrt(summary.anchor_error)
    summary["cosine"]=summary.inner/np.sqrt((summary.energy*summary.anchor_error).replace(0,np.nan))
    summary["oracle_scale"]=summary.inner/summary.energy.replace(0,np.nan)
    summary["oracle_nonnegative_gain"]=summary.inner.clip(lower=0).pow(2)/summary.energy.replace(0,np.nan)
    summary.to_csv(OUT/"updates.csv")
    pd.DataFrame(grads).to_csv(OUT/"gradient_alignment.csv",index=False)
    pd.DataFrame(early).to_csv(OUT/"first_epoch.csv",index=False)
    write(OUT/"replay.json",dict(source=sha(__file__),device=str(DEVICE),torch=str(torch.__version__),
        data=dict(fit=384,select=256),origins_sha=sha(OUT/"origins.csv.gz"),receipts=receipts))


if __name__=="__main__":
    main()
