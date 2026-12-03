"""Frozen decoder transfer study. No training or clustering entry points."""
import copy
import hashlib
import json
import subprocess
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from analysis_v02 import accumulate, local_frame
from audit_v03 import evaluate
from development_v03 import project_path
from experiment import DEVICE, batches, install_geometry
from factorial_v02 import generate
from mechanism_v03 import CFG, COLS, apply_frames, predict, true_bank
from native import sha, write
from plugin import Candidates, Plugin, context
from settings import fingerprint
from study_v02 import tensor_hash

OUT = Path("reports_v04")
OLD = Path("reports_v03")
SEEDS = (2027, 2028, 2029)
METHODS = {"K1_multi":"dynamic_multi", "K1_routed_cross":"routed_single_cross",
           "K1_global_cross":"global_single_cross"}
CONDITIONS = ("K0", *METHODS, "K2", "K3")


def digest(*values):
    h = hashlib.sha256()
    for value in values:
        if torch.is_tensor(value):
            value = value.detach().cpu().numpy()
        a = np.ascontiguousarray(value)
        h.update(str((str(a.dtype), a.shape)).encode())
        h.update(a.tobytes())
    return h.hexdigest()


def check_file(path, audit):
    if not path.is_file() or path.stat().st_size < 512:
        raise FileNotFoundError(path)
    with path.open("rb") as f:
        if f.read(4) != b"PK\x03\x04":
            raise FileNotFoundError(f"unmaterialized archive {path}")
    ref="1eaa2d3abaf1a0eff585cc25460b6bd195400329"
    blob=subprocess.check_output(["git","rev-parse",ref+":"+path.as_posix()],text=True).strip()
    actual=subprocess.check_output(["git","hash-object",str(path)],text=True).strip()
    if actual!=blob:
        raise ValueError(f"archive differs from reference commit: {path}")
    audit[str(path)] = dict(bytes=path.stat().st_size, sha256=sha(path), git_blob=blob, source="v03", status="inspected")


def encoder(weights):
    return {k:v for k,v in weights.items() if not k.startswith("heads.") and k != "time_basis"}


def load_candidate(path, kind, cfg, original, audit):
    check_file(path, audit)
    state = torch.load(path, weights_only=True, map_location="cpu")
    net = Candidates(cfg, len(COLS))
    if kind == "original":
        assert state["seed"] == cfg.seed
        state = state["weights"]
    else:
        net.reset_heads(16, kind, 16, cfg.seed+3100)
        if kind == "dct":
            assert torch.equal(net.time_basis, state["time_basis"])
    net.load_state_dict(state, strict=True)
    enc = encoder(state)
    if original is not None:
        assert enc.keys() == original.keys() and all(torch.equal(v,original[k]) for k,v in enc.items())
    audit[str(path)].update(status="strict_loaded", candidate=tensor_hash(net),
                            encoder=digest(*(enc[k] for k in sorted(enc))), decoder=kind, target=[0],
                            basis_dim=16 if kind=="dct" else None, params=sum(v.numel() for v in net.parameters()))
    return net.eval().requires_grad_(False).to(DEVICE), enc


def frames(p):
    q, mask = p.q.cpu().numpy(), p.mask.cpu().numpy()
    return [[v[:,keep].astype(float) for v,keep in zip(row,m)] for row,m in zip(q,mask)]


def routes(p, ds):
    parts = [[],[],[]]
    for x,b,_,_ in batches(ds, cfg=p.cfg):
        j,_,bad = p.route(x,b)
        for dest, t in zip(parts, (j,bad,context(x,b,p.indices,p.cfg))):
            dest.append(t.cpu().numpy())
    return tuple(np.concatenate(part) for part in parts)


def score(bank, ids, proposals, r, mu):
    m, r, mu = [np.asarray(v,dtype=float) for v in (proposals,r,mu)]
    v = apply_frames(bank,ids,m)
    pmu = apply_frames(bank,ids,np.broadcast_to(mu[:,None],m.shape))
    delta = v.sum(1)
    noise = r-mu
    residual = r-delta
    cand = ((m-mu[:,None])**2).mean((0,2))
    omission = np.square(mu-pmu.sum(1)).mean()
    coefficients = np.square(pmu-v).mean((0,2))
    signal = np.square(mu-delta).mean()
    gain = (2*r[:,None]*v-v*v).mean(2)
    cross = (2*noise*(mu-delta)).mean()
    mse = np.square(residual).mean()
    trace = 0.
    gram_error = 0.
    for j in np.unique(ids):
        take = ids==j
        qs = bank[j]
        joint = np.column_stack(qs)
        gram_error = max(gram_error,float(np.abs(joint.T@joint-np.eye(joint.shape[1])).max(initial=0)))
        for k,q in enumerate(qs):
            a,b = r[take],m[take,k]
            op = (a.T@b + b.T@a - b.T@b)/r.size
            trace += np.trace(q.T@op@q)
    delete = np.square(residual[:,None]+v).mean(2)-np.square(residual).mean(1)[:,None]
    checks = dict(orthogonality=gram_error, trace=abs(trace-(np.square(r).mean()-mse)),
                  attribution=np.max(abs(gain.sum(1)-(np.square(r)-np.square(residual)).mean(1))),
                  deletion=np.max(abs(delete-gain)), signal=abs(signal-omission-coefficients.sum()),
                  noise=abs(mse-(np.square(noise).mean()+signal+cross)))
    assert max(checks.values()) < 3e-5, checks
    return dict(base_mse=np.square(r).mean(),base_mae=abs(r).mean(),raw_mse=mse,raw_mae=abs(residual).mean(),
                raw_gain=np.square(r).mean()-mse,raw_improvement_pct=100*(1-mse/np.square(r).mean()),
                candidate_mean_signal_error=cand.mean(),per_head_signal_error=cand.tolist(),cross_candidate_signal_error=cand[2],
                plugin_signal_error=signal,space_omission=omission,coefficient_error=coefficients.sum(),
                per_head_coefficient_error=coefficients.tolist(),observed_noise=np.square(noise).mean(),finite_sample_cross=cross,
                branch_gain=gain.mean(0).tolist(), zero_correction=np.all(delta==0,axis=1).mean(),
                ranks=[[q.shape[1] for q in row] for row in bank],
                mean_total_rank=np.mean([sum(q.shape[1] for q in bank[j]) for j in ids]),checks=checks)


def residual(ds):
    return (ds.tensors[2]-ds.tensors[1]).numpy()


def estimate_bank(data, proposals, route, cfg, true=False):
    ds,s,*_ = data["geom"]
    j, bad = (s+1,np.zeros(len(s),bool)) if true else route["geom"][:2]
    return accumulate(residual(ds),proposals["geom"][:,:,:,None],j,bad,cfg)


def record_replay(out, seed, kind, name, value, expected, **meta):
    error = abs(value-expected)
    out.append(dict(seed=seed,decoder=kind,metric=name,value=value,archived=expected,error=error,**meta))
    assert error < 5e-6, (name, value, expected)


@torch.no_grad()
def run_seed(seed, archive, rows, replay, audit, configs):
    cfg = CFG(seed)
    folder = OLD/"synthetic"/str(seed)
    bank_path = folder/"risk_bank.pt"
    check_file(bank_path, audit)
    old = Plugin.load(bank_path).to(DEVICE)
    original, enc = load_candidate(folder/"original_identity.pt","original",cfg,None,audit)
    assert old.h==16 and old.indices==(0,) and old.cfg==cfg and old.meta["columns"]==COLS
    assert tensor_hash(original)==tensor_hash(old.experts)
    audit[str(bank_path)].update(status="strict_loaded",candidate=tensor_hash(old.experts),use="frozen_router_and_K0_frame")
    data, axes = generate(4,seed,"core")
    route = {s:routes(old,part[0]) for s,part in data.items()}
    data_ids = {s:dict(n=len(d[0]),samples=digest(*d[0].tensors),oracle=digest(d[1],d[4]),
                       context=digest(route[s][2]),assignments=digest(*route[s][:2])) for s,d in data.items()}
    router_id = digest(old.mean,old.std,old.centers,old.cutoff,old.nproto)
    configs[str(seed)] = dict(config=asdict(cfg),generator="generate(4,seed,'core')",target_indices=[0],columns=COLS,
                              splits=data_ids,router_id=router_id,label_use=dict(fit="historical training",geom="geometry and K3 matching",
                              select="historical early stop and new K1 gate",test="observed development scoring"))
    ds,states,_,_,mu = data["test"]
    rt = residual(ds)[:,:,0]
    gj = data["geom"][1]
    tj,bad,_ = route["test"]
    old_prop = {s:predict(original,data[s][0]) for s in ("geom","test")}
    tm = estimate_bank(data,old_prop,route,cfg,True)
    for name,bank,ids in [("A_learned_router",frames(old),np.where(bad|(old.support.cpu().numpy()[tj]<cfg.min_support),0,tj)),
                          ("B_true_state",local_frame(tm,cfg),states+1)]:
        val=score(bank,ids,old_prop["test"],rt,mu)["raw_mse"]
        expected=archive.query("seed==@seed and method==@name").iloc[0].mse
        record_replay(replay,seed,"original",name,val,expected)
    x=ds.tensors[0][:64].to(DEVICE)
    original_views=original.encode_views(x,[0],(0,1,2))
    for kind in ("scalar","dct"):
        path=folder/f"{kind}_400.pt"
        try:
            net,_ = load_candidate(path,kind,cfg,enc,audit)
            for k,v in net.encode_views(x,[0],(0,1,2)).items():
                assert torch.equal(v,original_views[k])
        except (ValueError,RuntimeError,AssertionError,FileNotFoundError) as e:
            status="BLOCKED_MISSING_ARTIFACT" if isinstance(e,FileNotFoundError) else "BLOCKED_IDENTITY_MISMATCH"
            rows.extend(dict(seed=seed,decoder=kind,condition=k,status=status,reason=str(e)) for k in CONDITIONS)
            continue

        dest=OUT/"synthetic"/str(seed)/kind
        dest.mkdir(parents=True,exist_ok=True)
        bindings={s:fingerprint([tensor_hash(net),cfg.digest,digest(*d[0].tensors[:2]),digest(d[0].tensors[3])]) for s,d in data.items()}
        cache=dest/"proposals.npz"
        receipt=dest/"cache.json"
        if cache.exists() and receipt.exists():
            saved=json.loads(receipt.read_text())
            if saved["inputs"]!=bindings or saved["sha256"]!=sha(cache):
                raise ValueError(f"proposal cache identity mismatch: {cache}")
            with np.load(cache,allow_pickle=False) as f:
                prop={s:f[s] for s in data}
        else:
            prop={s:predict(net,d[0]) for s,d in data.items()}
            np.savez(cache,**prop)
        cache_id=fingerprint([bindings,{s:digest(v) for s,v in prop.items()}])
        write(receipt,dict(inputs=bindings,outputs={s:digest(v) for s,v in prop.items()},sha256=sha(cache),id=cache_id))
        audit[str(path)].update(cache_id=cache_id,cache=str(dest/"proposals.npz"),cache_sha=sha(dest/"proposals.npz"),
                                encoder_output=digest(*original_views.values()))
        err=np.square(prop["test"]-mu[:,None]).mean()
        ref=archive.query("seed==@seed and method==@kind and epochs_limit==400").iloc[0]
        record_replay(replay,seed,kind,"candidate_mean_signal_error",err,ref.signal_error,actual_epochs=int(ref.epochs))
        p=copy.deepcopy(old)
        p.experts=net
        p.meta=dict(p.meta,columns=COLS,targets=[COLS[0]],target_indices=[0],scale="generator_native",
                    decoder=dict(kind=kind,dim=16,seed=seed+3100))
        discovery=fingerprint([data_ids["geom"]["samples"],bindings["geom"],digest(prop["geom"]),router_id,cfg.digest])
        moments=estimate_bank(data,prop,route,cfg)
        install_geometry(p,moments,cfg,discovery_id=discovery)
        oracle=estimate_bank(data,prop,route,cfg,True)
        assignment=[]
        for j in (0,1):
            q=axes[:,4*j:4*j+4]
            m=prop["geom"][gj==j]@q
            r=residual(data["geom"][0])[gj==j,:,0]@q
            assignment.append((2*r[:,None]*m-m*m).mean(0).argmax(0).tolist())
        for name in CONDITIONS:
            on=None
            record=None
            forward=None
            group,ood=tj,bad
            if name in METHODS:
                model=project_path(p,METHODS[name],discovery)
                sel=evaluate(model,data["select"][0])["loss"]
                on=model.select(sel[:,0],sel[:,2],data["select"][0].tensors[3].numpy())
                record=model.selection
                model.save(dest/(name+".pt"))
                forward=evaluate(model,ds)
                bank=frames(model)
                support=model.support.cpu().numpy()
            elif name=="K0":
                bank=frames(old)
                support=old.support.cpu().numpy()
            elif name=="K2":
                bank=local_frame(oracle,cfg)
                support=np.array([m.n for m in oracle])
                group,ood=states+1,np.zeros(len(states),bool)
            else:
                bank=true_bank(axes,4,assignment)
                group,ood=states,np.zeros(len(states),bool)
                support=np.bincount(gj,minlength=2)
            low=support[group]<cfg.min_support
            ids=np.where(ood|low,0,group)
            if name=="K1_global_cross": ids=np.zeros_like(ids)
            s=score(bank,ids,prop["test"],rt,mu)
            active=(ids>0) if name!="K3" else np.ones(len(ids),bool)
            local=active & np.array([sum(q.shape[1] for q in bank[j])>0 for j in ids])
            if forward:
                np.testing.assert_array_equal(ids,forward["state"])
                projected=apply_frames(bank,ids,prop["test"].astype(float))
                err=rt.astype(float)-projected.sum(1)
                expected_losses=np.column_stack((np.square(err).mean(1),abs(err).mean(1)))
                np.testing.assert_allclose(forward["loss"][:,2:4],expected_losses,atol=5e-6,rtol=0)
                expected_gain=(2*rt[:,None]*projected-projected**2).mean(2)
                np.testing.assert_allclose(forward["gains"][:,0],expected_gain,atol=5e-6,rtol=0)
                rank=np.array([[u.shape[1] for u in bank[j]] for j in ids])
                np.testing.assert_array_equal(forward["rank"],rank*on)
                s["max_origin_raw_score_error"]=float(abs(forward["loss"][:,2:4]-expected_losses).max())
                mean=forward["loss"].mean(0)
                np.testing.assert_allclose(mean[:4],[s["base_mse"],s["base_mae"],s["raw_mse"],s["raw_mae"]],atol=5e-6,rtol=0)
                np.testing.assert_allclose(mean[4:],mean[2:4] if on else mean[:2],atol=5e-6,rtol=0)
                s.update(gated_mse=mean[4],gated_mae=mean[5],gated_gain=mean[0]-mean[4],
                         gated_improvement_pct=100*(1-mean[4]/mean[0]),gated_local_execution=local.mean()*on,
                         gated_space_omission=s["space_omission"] if on else np.square(mu).mean(),
                         gated_coefficient_error=s["coefficient_error"] if on else 0.,gated_mean_rank=s["mean_total_rank"]*on,
                         gated_zero_correction=s["zero_correction"] if on else 1.,audit_fast_error=forward["fast_error"])
            rows.append(dict(seed=seed,decoder=kind,condition=name,status="OK",role="deployable_development" if forward else "diagnostic_only",
                             gate=("ON" if on else "OFF") if forward else "NOT_APPLICABLE",selection=record,
                             geometry_id=fingerprint([[digest(q) for q in block] for block in bank]),cache_id=cache_id,
                             data_id=data_ids["test"]["samples"],candidate=tensor_hash(net),router=router_id if name not in ("K2","K3") else "generator_state",
                             support=support.tolist(),raw_local_execution=local.mean(),ood_trigger=ood.mean(),low_support_trigger=low.mean(),
                             ood_fallback=ood.mean() if name!="K1_global_cross" else 0.,low_support_fallback=(low&~ood).mean() if name!="K1_global_cross" else 0.,
                             true_local_rank=4,rank_cap=cfg.rank_cap,assignment=assignment if name=="K3" else None,**s))
        assert sha(path)==audit[str(path)]["sha256"]


def main():
    archive=pd.read_csv(OLD/"mechanism_results.csv")
    rows,replay,audit,configs=[],[],{},{}
    for seed in SEEDS:
        run_seed(seed,archive,rows,replay,audit,configs)
        print(seed,"completed",flush=True)
    pd.DataFrame(rows).to_csv(OUT/"mechanism_results.csv",index=False)
    write(OUT/"mechanism_results.json",rows)
    pd.DataFrame(replay).to_csv(OUT/"candidate_baseline_replay.csv",index=False)
    write(OUT/"artifact_audit.json",audit)
    write(OUT/"resolved_configs.json",configs)
    write(OUT/"decomposition_checks.json",[dict(seed=r["seed"],decoder=r["decoder"],condition=r["condition"],**r["checks"]) for r in rows if r["status"]=="OK"])


if __name__=="__main__":
    with threadpool_limits(1):
        main()
