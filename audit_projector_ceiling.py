"""Exact empirical ceiling over one time-constant orthogonal gate per month/channel.

Historical gates and hindsight gates share the same select-chosen ungated ridge output.
Never use the hindsight tensors as deployable weights.
"""
import numpy as np
import pandas as pd
import torch

from adaptive_data import OUT
from component_v06 import atomic_save
from fit_weather_moment_ridge import DEST as PRIOR
from native import sha, write
from oci_study import DEVICE, read
from orthogonal_bands import cosine_basis
from probe_weather_bands import LAM, data
from replay_adaptive import Archive
from summarize_adaptive import paired_intervals, seed_effects
from weather_moment_ridge import features

DEST = OUT/"ceiling"
H,R = 96,8
KINDS = ("whole","dct","free")
CHECKS = {}


def check(key,x,y,tol=1e-9):
    err = float(torch.as_tensor(x-y).abs().max())
    if not np.isfinite(err) or err>tol:
        raise ArithmeticError(f"{key} mismatch {err}")
    CHECKS[key] = max(CHECKS.get(key,0.),err)


def operator(a,p):
    # Uncentered second moments. Subtracting the mean changes the objective.
    cross = a.mT@p
    d = (cross+cross.mT-p.mT@p)/(a.size(1)*H)
    return (d+d.mT)*.5


def trace(d,p):
    return (d*p.mT).sum((-2,-1))


def solve(d):
    eye = torch.eye(R,dtype=d.dtype,device=d.device)
    diag = d.diagonal(dim1=-2,dim2=-1)
    w,v = torch.linalg.eigh(d)
    # Exact mathematical rule is lambda > 0. Only roundoff-scale nulls are set to zero.
    tol = 32*torch.finfo(d.dtype).eps*w.abs().amax(-1,keepdim=True)
    gates = dict(whole=eye*(diag.sum(1)>0)[:,None,None],
                 dct=torch.diag_embed((diag>0).to(d)),
                 free=(v*(w>tol)[:,None,:])@v.mT)
    masks = ((torch.arange(1<<R,device=d.device)[:,None]>>torch.arange(R,device=d.device))&1).to(d)
    check("dct_enumeration",trace(d,gates["dct"]),(diag@masks.T).amax(1))
    check("whole",trace(d,gates["whole"]),diag.sum(1).clamp_min(0))
    check("positive_sum",trace(d,gates["free"]),w.clamp_min(0).sum(1))
    for proj in gates.values():
        check("symmetry",proj,proj.mT)
        check("idempotence",proj@proj,proj)
    # Ky Fan equality at every fixed rank, including zero.
    for r in range(R+1):
        q = v[:,:,R-r:]
        check("rank_objective",trace(d,q@q.mT),w[:,R-r:].sum(1))
    return gates,w.flip(1)


def historical(t,fold,q,prior):
    x,y,_ = data(t,t.indices(fold,"fit"),q)
    z,a,e = data(t,t.indices(fold,"select"),q)
    center,scale = x.mean(1,keepdim=True),x.std(1,correction=0,keepdim=True)
    scale = torch.where(scale>1e-8,scale,1.)
    x,z = (x-center)/scale,(z-center)/scale
    bias = y.mean(1,keepdim=True)
    gram = x.mT@x/x.size(1)
    rhs = x.mT@(y-bias)/x.size(1)
    eye = torch.eye(gram.size(-1),device=DEVICE,dtype=x.dtype)
    weights = torch.stack([torch.linalg.solve(gram+lam*eye,rhs) for lam in LAM],1)
    preds = torch.stack([z@w+bias for w in weights.unbind(1)],1)
    scores = (((2*a[:,None]-preds)*preds).mean(2)/H).sum(-1)
    best,idx = scores.max(1)
    ch = torch.arange(len(idx),device=DEVICE)
    weights = weights[ch,idx]  # retain these weights even when the whole gate closes
    p = z@weights+bias
    d = operator(a,p)
    gates,_ = solve(d)
    check("lambda_gain",trace(d,torch.eye(R,device=DEVICE,dtype=d.dtype).expand_as(d)),best)
    labels = t.bank.meta["targets"]
    rows = prior[prior.fold==fold].set_index("channel").loc[labels]
    ridge = [LAM[j] for j in idx.tolist()]
    np.testing.assert_array_equal(rows.ridge.to_numpy(),ridge)
    np.testing.assert_array_equal(rows.enabled.to_numpy(),gates["whole"][:,0,0].bool().cpu().numpy())
    check("archived_select_gain",best.cpu().numpy(),rows.select_gain.to_numpy())
    for proj in gates.values():
        delta = (p@proj)@q.T
        check("select_time_gain",e.square().mean((1,2))-(e-delta).square().mean((1,2)),trace(d,proj))
    return dict(version="fixed-ridge-projector-v1",fold=fold,channels=labels,basis=q,weights=weights,bias=bias,
                center=center,scale=scale,ridge=ridge,select_D=d,projectors=gates,
                windows=sha(OUT/fold/"windows.json"),timeline=sha(OUT/"timeline.json"))


def evaluate(t,model,prior,details,spectra,panels):
    q,fold,labels = model["basis"],model["fold"],model["channels"]
    ids = t.indices(fold,"evaluation")
    preds,errors = [],[]
    for i in range(0,len(ids),48):
        x,b,y,_ = t.batch(ids[i:i+48])
        z = (features(x,b)-model["center"])/model["scale"]
        preds.append(z@model["weights"]+model["bias"])
        errors.append((y.double()-b).permute(2,0,1))
    p,e = torch.cat(preds,1),torch.cat(errors,1)
    a = e@q
    d = {"select":model["select_D"],"hindsight":operator(a,p)}
    hindsight,_ = solve(d["hindsight"])
    atomic_save(DEST/f"projector_{fold}_hindsight_ONLY.pt",
                dict(warning="Evaluation labels used. Diagnostic only.",evaluation_D=d["hindsight"],
                     projectors=hindsight))
    eye = torch.eye(R,device=DEVICE,dtype=q.dtype).expand_as(d["select"])
    policies = {"base":torch.zeros_like(eye),"raw":eye}
    for source,gates in [("select",model["projectors"]),("hindsight",hindsight)]:
        for kind in KINDS:
            policies[source+"_"+kind] = gates[kind]
        _,values = solve(d[source])
        for i,c in enumerate(labels):
            w = values[i].tolist()
            row = dict(fold=fold,channel=c,source=source,**{f"eigen_{k+1}":v for k,v in enumerate(w)})
            row.update({f"optimal_gain_rank_{k}":sum(w[:k]) for k in range(R+1)})
            spectra.append(row)
    base = e.square().mean(2)
    masks = {"all":np.ones(len(labels),dtype=bool),"no_rain":np.array(labels)!="rain (mm)",
             "rain_only":np.array(labels)=="rain (mm)"}
    if masks["rain_only"].sum()!=1:
        raise ValueError("Missing rain target")
    for name,proj in policies.items():
        moved = p@proj
        err = e-moved@q.T
        mse,mae = err.square().mean(2),err.abs().mean(2)
        check("evaluation_time_gain",base.mean(1)-mse.mean(1),trace(d["hindsight"],proj))
        check("evaluation_origin_gain",base-mse,((2*a-moved)*moved).sum(2)/H)
        for source in d:
            cap = trace(d[source],policies[source+"_free"])
            check("ceiling_violation",(trace(d[source],proj)-cap).clamp_min(0),0.)
        ranks = proj.diagonal(dim1=-2,dim2=-1).sum(1).round().long()
        for i,c in enumerate(labels):
            details.append(dict(fold=fold,channel=c,n=len(ids),arm=name,ridge=model["ridge"][i],
                         rank=int(ranks[i]),mse=float(mse[i].mean()),mae=float(mae[i].mean()),
                         select_gain=float(trace(d["select"][i],proj[i])),
                         evaluation_gain=float(trace(d["hindsight"][i],proj[i]))))
        for scope,mask in masks.items():
            ms = mse[mask].mean(0).cpu().numpy()
            if scope=="all" and name in ("base","select_whole"):
                ref = "base" if name=="base" else "low_joint"
                expected = prior[(prior.fold==fold)&(prior.arm==ref)].set_index("origin").loc[t.ticks[ids]]
                check("archived_origin_mse",ms,expected.mse.to_numpy())
            panels.append(pd.DataFrame(dict(fold=fold,origin=t.ticks[ids],scope=scope,arm=name,mse=ms,
                                           mae=mae[mask].mean(0).cpu().numpy(),rank=float(ranks[mask].double().mean()))))


def aggregate(panel,details):
    monthly = panel.groupby(["scope","fold","arm"],as_index=False)[["mse","mae","rank"]].mean()
    all_months = panel.groupby(["scope","arm"],as_index=False)[["mse","mae","rank"]].mean().assign(fold="all")
    scores = pd.concat([monthly,all_months],ignore_index=True)
    for ref in ("base","select_whole","select_dct","hindsight_dct"):
        baselines = scores[scores.arm==ref][["scope","fold","mse"]].rename(columns={"mse":"ref"})
        scores = scores.merge(baselines,on=["scope","fold"],validate="many_to_one")
        scores["gain_over_"+ref] = scores.pop("ref")-scores.mse
    scores.to_csv(DEST/"projector_summary.csv",index=False)
    # Conditional uncertainty for historical rules only. Do not treat fitted hindsight as a fixed estimator.
    pairs = [(a,b,"mse") for a,b in [("select_whole","base"),("select_dct","base"),("select_free","base"),
                                     ("select_dct","select_whole"),("select_free","select_whole"),
                                     ("select_free","select_dct")]]
    intervals = []
    for scope,g in panel.groupby("scope"):
        part = scores[scores.scope==scope].assign(seed=0,n_origins=0)
        effects = seed_effects(part[part.fold!="all"],part[part.fold=="all"],pairs)
        ci,_ = paired_intervals(g,pairs,effects)
        intervals.append(ci.drop(columns="primary").assign(scope=scope))
    pd.concat(intervals).rename(columns={"positive_fold_seeds":"positive_months","n_fold_seeds":"months"}).to_csv(
        DEST/"projector_paired.csv",index=False)
    details.groupby(["arm","rank"]).size().rename("month_channels").reset_index().to_csv(
        DEST/"projector_ranks.csv",index=False)
    lines = ["# 各月误差、相对冻结基模的增益与平均启用秩","",
             "每格依次列出 MSE、基模 MSE 减该项 MSE、平均秩。平均秩按起点和纳入的通道等权。"
             "后验项使用评价月真实标签，只是回看上界。去掉 rain 只影响汇总。",""]
    for scope,title in [("all","全部 21 通道"),("no_rain","去 rain 后 20 通道"),("rain_only","仅 rain")]:
        for src,description in [("select","按选择周确定"),("hindsight","按评价月回看")]:
            lines.extend([f"## {title}，{description}","",
                          "|月份|冻结基模|原始全开|整组|逐坐标|任意投影|","|---|---|---|---|---|---|"])
            for fold,part in scores[scores.scope==scope].groupby("fold"):
                vals = part.set_index("arm")
                cells = []
                for name in ("base","raw",*(src+"_"+k for k in KINDS)):
                    r = vals.loc[name]
                    cells.append(f"{r.mse:.7f} / {r.gain_over_base:+.7f} / {r['rank']:.3f}")
                lines.append("|"+"|".join([fold,*cells])+"|")
            lines.append("")
    (DEST/"projector_tables.md").write_text("\n".join(lines),encoding="utf8")
    print(scores[scores.fold=="all"].to_string(index=False))


@torch.inference_mode()
def main():
    DEST.mkdir(parents=True,exist_ok=True)
    t = Archive()
    q = cosine_basis(H,device=DEVICE)[:,:R]
    check("gram",q.T@q,torch.eye(R,dtype=q.dtype,device=DEVICE))
    choices = pd.read_csv(PRIOR/"ridge_choices.csv")
    choices = choices[choices.arm=="low_joint"]
    files = {}
    for path in sorted(OUT.glob("2021-*/windows.json")):
        if sha(path)!=read(path.parent/"2027"/"union.json")["inputs"]["windows"]:
            raise ValueError("Changed windows")
        fold = path.parent.name
        model = historical(t,fold,q,choices)
        checkpoint = DEST/f"projector_{fold}_historical.pt"
        atomic_save(checkpoint,model)
        files[checkpoint.name] = sha(checkpoint)
    write(DEST/"projector_history_lock.json",dict(weights=files,lambdas=LAM,code=sha("audit_projector_ceiling.py")))
    prior = pd.read_csv(PRIOR/"ridge_origins.csv.gz")
    details,spectra,panels = [],[],[]
    for name,digest in files.items():
        if sha(DEST/name)!=digest:
            raise ValueError("Historical weights changed")
        evaluate(t,torch.load(DEST/name,map_location=DEVICE,weights_only=True),prior,details,spectra,panels)
    details,panel = pd.DataFrame(details),pd.concat(panels,ignore_index=True)
    details.to_csv(DEST/"projector_channels.csv",index=False)
    pd.DataFrame(spectra).to_csv(DEST/"projector_spectrum.csv",index=False)
    panel.to_csv(DEST/"projector_origins.csv.gz",index=False,compression=dict(method="gzip",mtime=0))
    aggregate(panel,details)
    write(DEST/"projector_check.json",dict(errors=CHECKS,dtype="float64 after native FP32 forecast",
          prior={p:sha(PRIOR/p) for p in ("ridge_choices.csv","ridge_origins.csv.gz")},
          code={p:sha(p) for p in ("audit_projector_ceiling.py","fit_weather_moment_ridge.py",
                                   "probe_weather_bands.py","orthogonal_bands.py","weather_moment_ridge.py")},
          files={p.name:sha(p) for p in sorted(DEST.glob("projector_*")) if p.is_file()
                 and p.name!="projector_check.json" and p.suffix!=".md"}))
    print(CHECKS)


if __name__=="__main__":
    main()
