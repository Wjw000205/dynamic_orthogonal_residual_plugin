"""Verify dependencies before creating the common test sample. No training or selection."""
import math

import numpy as np
import pandas as pd
import torch

from evaluate_v04 import digest
from native import sha, write
from oci_net import OCINet
from oci_study import (CORE, EXTRA, DEVICE, PLAN, PRIMARY, ROOT, SEEDS, Control, FrozenBank,
                       geometry_seed, read, ridge_predict, sync)
from factorial_v02 import generate
from plugin import Plugin


def admit():
    archived = read("reports_independence/admitted.json")
    for r in archived:
        assert sha(r["path"])==r["sha"]
    extra = all(read(ROOT/f"runs/{s}/full/training.json")["best_select"] <
                read(ROOT/f"runs/{s}/initial/training.json")["best_select"] for s in PRIMARY)
    rows = []
    for seed in SEEDS:
        for arm in CORE+(EXTRA if extra and seed in PRIMARY else []):
            dest = ROOT/f"runs/{seed}/{arm}"
            rec = read(dest/"training.json")
            path = dest/"selected.pt"
            src = rec["sources"]
            gs = geometry_seed(seed)
            assert sha(path)==rec["checkpoint"] and sha(ROOT/f"bank-{gs}.pt")==src["geometry"]
            assert src["plan"]==sha(ROOT/"protocol.json") and src["model_code"]==sha("oci_net.py")
            assert src["trainer_code"]==sha("oci_study.py")
            if rec.get("anchor_sha"):
                assert rec["anchor_sha"]==sha(dest.parent/"initial"/"selected.pt")
            rows.append(dict(seed=seed,arm=arm,path=path.as_posix(),sha=rec["checkpoint"]))
    rows += [r for r in archived if r["seed"] in PRIMARY]
    lock = ROOT/"admitted.json"
    if lock.exists():
        assert read(lock)==rows
    else:
        write(lock,rows)
    return rows


def audit_development():
    ds = generate(4,PLAN["development_seed"],"core")[0]["test"]
    hist = []
    for seed in PRIMARY:
        bank = FrozenBank.load(ROOT/f"bank-{seed}.pt").to(DEVICE)
        cap = Plugin.load(f"reports_cap1_control/runs/{seed}/cap1_fixed/selected.pt").to(DEVICE).eval()
        x,b,y,ids = ds[0].tensors
        for ix in ids.split(64):
            xt,bt = x[ix].to(DEVICE),b[ix].to(DEVICE)
            out = cap(xt,bt)
            u = bank(xt,bt).columns().double()
            a = (u.mT @ out["components"].double().sum(1)).squeeze(-1)
            t = (u.mT @ torch.as_tensor(ds[-1][ix.numpy()],device=DEVICE).unsqueeze(-1)).squeeze(-1)
            an,tn,dot = a.norm(dim=1),t.norm(dim=1),(a*t).sum(1)
            h = bt.size(1)
            stats = dict(pred_len=an,target_len=tn,cos=dot/(an*tn),length=(an-tn).square()/h,
                         direction=2*(an*tn-dot)/h,total=(a-t).square().sum(1)/h,
                         oracle_scale_error=(a*(dot.clamp_min(0)/an.square())[:,None]-t).square().sum(1)/h,
                         deployed_mse=(out["prediction"].double()-y[ix].to(DEVICE)).square().mean((1,2)))
            hist.append(pd.DataFrame({k:v.cpu().numpy() for k,v in stats.items()}).assign(origin=ix.numpy(),seed=seed))
    rows = pd.concat(hist)
    g = rows.groupby("origin").total.mean()
    old = pd.read_csv("reports_residual_sign/per_seed.csv").query("arm=='cap1'").set_index("seed")
    computed = rows.groupby("seed").mean()
    np.testing.assert_allclose(computed.total,(old.signal_coeff_mag_error+old.signal_coeff_sign_penalty).loc[computed.index],
                               rtol=0,atol=1e-10)
    # Signed linear radial projection uses dot, without nonnegative clipping.
    radial = ((rows.cos*rows.target_len-rows.pred_len)**2/16).mean()
    write(ROOT/"development_replay.json",dict(n_origins=len(g),seed=PLAN["development_seed"],
          sample_sha=digest(*ds[0].tensors),signal=rows.total.mean(),length=rows.length.mean(),angle=rows.direction.mean(),
          cos=rows.cos.mean(),nonnegative_oracle=rows.oracle_scale_error.mean(),linear_radial=radial,
          linear_tangential=rows.total.mean()-radial,top1_share=g.nlargest(math.ceil(.01*len(g))).sum()/g.sum(),
          observed=rows.deployed_mse.mean()))


def describe(a,target,prefix,h):
    norm,tn = a.norm(dim=1),target.norm(dim=1)
    dot = (a*target).sum(1)
    unit = a/norm.clamp_min(PLAN["tau"])[:,None]
    active = norm>PLAN["tau"]
    delta = target-a
    r = (unit*delta).sum(1)
    radial = torch.where(active,r.square(),0.)
    tang = torch.where(active[:,None],delta-unit*r[:,None],delta)
    # Near-zero fallback energy is reported separately.
    return {prefix+"length":(norm-tn).square().mean(1)/h,
            prefix+"angle":(2*(norm*tn-dot)).mean(1)/h,
            prefix+"cos":(dot/(norm*tn).masked_fill(norm*tn==0,float("nan"))).mean(1),
            prefix+"radial":radial.mean(1)/h,
            prefix+"tangential":(tang.square()*active[:,None]).sum(1).mean(1)/h,
            prefix+"fallback":(tang.square()*(~active[:,None])).sum(1).mean(1)/h,
            prefix+"near":(~active).double().mean(1)}


@torch.no_grad()
def score_model(item,sample,bank):
    seed,arm,path = item["seed"],item["arm"],item["path"]
    traditional = arm in ("cap1","v05","private","shared","wide")
    if traditional:
        net = Plugin.load(path).to(DEVICE).eval()
    elif arm=="ridge":
        record = torch.load(path,map_location=DEVICE,weights_only=True)
        weights = record["weights"]*record["enabled"]
    elif "mlp" in arm:
        net = Control.load(path).to(DEVICE)
    else:
        net = OCINet.load(path).to(DEVICE)
    x,b,y,ids = sample[0].tensors
    mu = torch.from_numpy(sample[-1]).unsqueeze(-1)
    frames,comps = [],[]
    def predict(xt,bt,g):
        if traditional:
            return net(xt,bt,return_aux=False)
        if arm=="ridge":
            return ridge_predict(weights,xt,bt,g)
        return net(xt,bt,g)

    xt,bt = x[:64].to(DEVICE),b[:64].to(DEVICE)
    times = []
    for i in range(15):
        start = sync()
        if traditional:
            predict(xt,bt,None)
        else:
            predict(xt,bt,bank(xt,bt,arm=="single"))
        duration = sync()-start
        if i>=3:
            times.append(duration*1000)
    for it in ids.split(64):
        xt,bt,yt,mut = [v[it].to(DEVICE) for v in (x,b,y,mu)]
        g = bank(xt,bt,arm=="single")
        u = g.columns().double()
        q = u[:,None]*g.masks()[:,:,None]
        initial = None
        if traditional:
            o = net(xt,bt)
            assert torch.equal(o["state_id"],g.state)
            pred = o["prediction"]
        elif arm in ("ridge","mlp","aligned_mlp","frozen_mlp"):
            pred = predict(xt,bt,g)
        else:
            o = net(xt,bt,g,True)
            pred,initial = o["final_prediction"],o["initial_coefficients"].double()
        delta = pred.double()-bt.double()
        e = yt.double()-bt.double()
        a = u.mT@delta
        obs,signal = u.mT@e,u.mT@mut
        mse = lambda v:v.square().mean((1,2))
        coef = lambda v:v.square().sum((1,2))/(bt.size(1)*bt.size(2))
        parts = q@a[:,None]
        gain = (2*parts*e[:,None]-parts.square()).mean((2,3))
        out = dict(mse=mse(e-delta),mae=(e-delta).abs().mean((1,2)),base=mse(e),obs_coef=coef(a-obs),
                   signal=coef(a-signal),signal_omission=mse(mut-u@signal),obs_omission=mse(e-u@obs),
                   signal_oracle_mse=mse(e-u@signal),state=g.state)
        out.update(describe(a,signal,"final_",bt.size(1)))
        torch.testing.assert_close(out["signal"],out["final_length"]+out["final_angle"],atol=1e-11,rtol=1e-10)
        torch.testing.assert_close(out["mse"],out["obs_omission"]+out["obs_coef"],atol=3e-6,rtol=1e-5)
        torch.testing.assert_close(out["base"]-out["mse"],gain.sum(1),atol=3e-6,rtol=1e-5)
        if initial is not None:
            n = initial.norm(dim=1,keepdim=True)
            unit = initial/n.clamp_min(PLAN["tau"])
            for target,name in ((signal,"signal"),(obs,"obs")):
                out.update(describe(initial,target,"anchor_"+name+"_",bt.size(1)))
                err = a-target
                par = (unit*err).sum(1,keepdim=True)
                out[name+"_residual_radial"] = coef(par*(n>PLAN["tau"]))
                out[name+"_residual_tangential"] = coef((err-unit*par)*(n>PLAN["tau"]))
                out[name+"_fallback_error"] = coef(err*(n<=PLAN["tau"]))
                torch.testing.assert_close(coef(err),sum(out[name+k] for k in
                      ("_residual_radial","_residual_tangential","_fallback_error")),atol=1e-11,rtol=1e-10)
        frames.append(pd.DataFrame({k:v.cpu().numpy() for k,v in out.items()}).assign(origin=it.numpy(),seed=seed,arm=arm))
        for k in range(g.slots):
            comps.append(dict(slot=k,n=len(it),energy=mse(parts[:,k]).sum().item(),
                              gain=gain[:,k].sum().item(),negative=(gain[:,k]<0).sum().item()))
    f = pd.concat(frames,ignore_index=True)
    c = pd.DataFrame(comps).groupby("slot").sum()
    c = c[["energy","gain","negative"]].div(c.n,axis=0).reset_index().assign(seed=seed,arm=arm)
    return f,c,dict(seed=seed,arm=arm,batch=64,inference_ms=np.median(times))


def summarize(df):
    keys=["seed","arm"]
    numeric = df.drop(columns=["origin","state"]).groupby(keys).mean().reset_index()
    numeric.to_csv(ROOT/"by_seed.csv",index=False)
    primary = df[df.seed.isin(PRIMARY)]
    primary.drop(columns=["seed","origin","state"]).groupby("arm").mean().to_csv(ROOT/"primary.csv")
    pivot = primary.pivot(index=["origin","seed"],columns="arm",values=["signal","mse","mae"])
    pairs = []
    for metric in ("signal","mse","mae"):
        table = pivot[metric]
        for arm in table.columns.drop("full"):
            d = (table[arm]-table.full).groupby("origin").mean()
            se = d.std()/math.sqrt(len(d))
            pairs.append(dict(metric=metric,reference=arm,reference_minus_full=d.mean(),
                              lower=d.mean()-1.96*se,upper=d.mean()+1.96*se,n=len(d)))
    pd.DataFrame(pairs).to_csv(ROOT/"paired.csv",index=False)
    tail=[]
    for arm,group in primary.groupby("arm"):
        orig = group.groupby("origin")[["mse","signal"]].mean()
        for metric in orig:
            for f in (.01,.05,.10):
                n = math.ceil(f*len(orig))
                tail.append(dict(arm=arm,metric=metric,fraction=f,n=n,share=orig[metric].nlargest(n).sum()/orig[metric].sum()))
    pd.DataFrame(tail).to_csv(ROOT/"tails.csv",index=False)


@torch.no_grad()
def main():
    rows = admit()
    audit_development()
    sample = generate(4,PLAN["test_seed"],"core")[0]["test"]
    frames,comps,times = [],[],[]
    for item in rows:
        bank = FrozenBank.load(ROOT/f'bank-{geometry_seed(item["seed"])}.pt').to(DEVICE)
        f,c,t = score_model(item,sample,bank)
        frames.append(f)
        comps.append(c)
        times.append(t)
    df = pd.concat(frames,ignore_index=True)
    assert not df.duplicated(["seed","arm","origin"]).any()
    df.to_csv(ROOT/"origin_metrics.csv.gz",index=False)
    pd.concat(comps).to_csv(ROOT/"components.csv",index=False)
    pd.DataFrame(times).to_csv(ROOT/"latency.csv",index=False)
    summarize(df)
    write(ROOT/"score_receipt.json",dict(test_seed=PLAN["test_seed"],data_sha=digest(*sample[0].tensors),
          signal_sha=digest(sample[-1]),admitted=sha(ROOT/"admitted.json"),score_code=sha(__file__),
          n_origins=len(sample[0]),model_origin_rows=len(df),models=len(rows),status="OK"))


if __name__=="__main__":
    main()

