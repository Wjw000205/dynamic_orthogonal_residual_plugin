"""Verify bound inputs, replay observed splits, and only then open the common holdout."""
from collections import defaultdict
from pathlib import Path
import json
import numpy as np
import pandas as pd
import torch

from audit_cap1_control import (ARMS,FRESH,HIST_NAMES,HISTORY,METRICS,OBSERVED,OUT,SEEDS,
                               dest,load_best,pinned,read,sha,write)
from evaluate_v04 import digest
from evaluate_v06 import timing
from experiment import DEVICE,batches
from factorial_v02 import generate
from plugin import Plugin
from score_coefficient_readout import evaluate
from train_v06 import clock
from verify_cap1_control import close

COMPARISONS = [
    ("Delta_group","cap1_fixed","cap6_fixed"),
    ("Delta_rotation","cap6_fixed","cap6_rotated"),
    ("Delta_combined","cap1_fixed","cap6_rotated"),
    *((arm+"_minus_v05",arm,"v05_space") for arm in ARMS[:3]),
]


def preflight():
    cfg = read(OUT/"resolved_configs.json")
    assert cfg["protocol_sha"] == sha(OUT/"protocol.md") and cfg["fresh_seed"] == FRESH
    pinned(HISTORY/"manifest.json")
    archived = read(HISTORY/"manifest.json")
    assert sha(HISTORY/"lineage.json") == archived["files"]["lineage.json"]
    lineage = read(HISTORY/"lineage.json")["artifacts"]
    models, records, missing = {},[],[]
    for seed in SEEDS:
        for arm in ARMS:
            try:
                if arm == "cap1_fixed":
                    root = dest(seed)
                    path = root/"selected.pt"
                    receipt = read(root/"selection.json")
                    rec = load_best(root/"best.pt")["training"]
                    assert sha(root/"best.pt")==receipt["best_sha"]==read(root/"receipt.json")["best_sha"]
                    assert rec["sources"]["protocol_sha"]==cfg["protocol_sha"] and rec["cap"]==1
                    assert rec["steps"]==2400 and not any(rec["state_updates"])
                    assert rec["best_epoch"]==receipt["best_epoch"] and len(rec["trace"])==101
                    control = load_best(HISTORY/"runs"/str(seed)/"fixed"/"best.pt")["training"]
                    for field in ("initial_shared","batch_order","union_hash","steps","shared_parameters"):
                        assert rec[field]==control[field], field
                    expected, selection = receipt["selected_sha"],receipt["selection"]["id"]
                else:
                    item = next(r for r in lineage if r["seed"]==seed and r["arm"]==HIST_NAMES[arm])
                    path = Path(item["path"])
                    expected,selection = item["sha"],item["selection"]
                assert sha(path)==expected
                p = Plugin.load(path).to(DEVICE).eval()
                assert p.stage.startswith("SELECTED_") and p.selection["id"]==selection
                assert p.selection["dependencies"]==p.dependency_id() and p.gate()==p.selection["enabled"]
                if arm=="cap1_fixed":
                    assert p.selection==receipt["selection"] and p.selection["id"]!=rec["sources"]["source_selection"]
                models[seed,arm]=p
                records.append(dict(seed=seed,arm=arm,path=path.as_posix(),sha=expected,selection=selection,
                                    dependency=p.dependency_id(),gate=p.gate()))
            except (OSError,ValueError,RuntimeError,AssertionError) as exc:
                missing.append(dict(seed=seed,arm=arm,status="BLOCKED_SOURCE" if arm in ARMS[:2] else "BLOCKED_REFERENCE",
                                    detail=repr(exc)))
    admission=dict(protocol_sha=cfg["protocol_sha"],artifacts=records,missing=missing)
    lock=OUT/"admitted.json"
    if lock.exists():
        assert read(lock)==admission, "admitted artifact set changed"
    if any(row["arm"] in ARMS[:2] for row in missing):
        write(OUT/"blocked.json",admission)
        raise RuntimeError("Incomplete primary pairs, holdout closed")
    write(lock,admission)
    return models


@torch.no_grad()
def diagnostics(p,ds,mu):
    per_origin,branch=[],[]
    errors=defaultdict(float)
    def check(label,a,b):
        errors[label]=max(errors[label],close(a,b))
    for x,b,y,o in batches(ds,cfg=p.cfg):
        aux=p(x,b)
        assert torch.equal(aux["base_prediction"],b)
        check("direct_fast",p(x,b,return_aux=False),aux["prediction"])
        obs=y.double()-b.double()
        truth=torch.as_tensor(mu[o],device=DEVICE,dtype=torch.float64).reshape_as(obs)
        noise=obs-truth
        q=aux["raw_geometry_columns"].double()
        proj=lambda z: q@(q.mT@z[:,None])
        projected=proj(truth)
        outside=(obs-proj(obs).sum(1)).square().mean((1,2))
        rows=dict(origin=o.numpy(),observed_union_omission=outside.cpu().numpy(),
                  noise_energy=noise.square().mean((1,2)).cpu().numpy())
        for mode,part,pred in (("raw","raw_components","raw_prediction"),("gated","components","prediction")):
            parts=aux[part].double()
            pred=aux[pred].double()
            check(mode+"_sum",pred,b.double()+parts.sum(1))
            check(mode+"_membership",q@(q.mT@parts),parts)
            resid=y.double()-pred
            mse=resid.square().mean((1,2))
            sig=truth-parts.sum(1)
            coeff=(projected-parts).square().mean((2,3)).sum(1)
            omit=(truth-projected.sum(1)).square().mean((1,2))
            cross=(2*noise*sig).mean((1,2))
            check(mode+"_oracle_risk",mse,omit+coeff+noise.square().mean((1,2))+cross)
            check(mode+"_observed_risk",mse,outside+(proj(obs)-parts).square().mean((2,3)).sum(1))
            gains=(2*obs[:,None]*parts-parts.square()).mean((2,3))
            deleted=(resid[:,None]+parts).square().mean((2,3))-mse[:,None]
            check(mode+"_delete",deleted,gains)
            check(mode+"_gain_sum",obs.square().mean((1,2))-mse,gains.sum(1))
            active=q.ne(0).any(2).sum(-1)
            if mode=="gated":
                active=active*int(aux["gate_enabled"])
            rows.update({mode+"_K":(active>0).sum(1).cpu().numpy(),mode+"_R":active.sum(1).cpu().numpy(),
                         mode+"_coefficient_error":coeff.cpu().numpy(),mode+"_noise_cross":cross.cpu().numpy(),
                         mode+"_total_gain":gains.sum(1).cpu().numpy()})
            for k in range(parts.shape[1]):
                branch.append(dict(mode=mode,slot=k,n=len(b),active_n=int((active[:,k]>0).sum()),
                                   gain_sum=float(gains[:,k].sum()),delete_sum=float(deleted[:,k].sum()),
                                   negative_n=int((gains[:,k]<0).sum())))
        per_origin.append(pd.DataFrame(rows))
    counts=pd.DataFrame(branch).groupby(["mode","slot"],as_index=False).sum()
    counts["gain_mean"]=counts.gain_sum/counts.n
    return pd.concat(per_origin,ignore_index=True),counts,dict(errors)


def paired(systems):
    effects,summary=[],[]
    for split,rows in systems.groupby("split"):
        for label,a,b in COMPARISONS:
            per_seed=[]
            for seed,group in rows.groupby("seed"):
                arms={arm:t.set_index("origin").sort_index() for arm,t in group.groupby("arm")}
                if a not in arms or b not in arms:
                    continue
                left,right=arms[a],arms[b]
                for col in ("state","raw_R","base_mse"):
                    np.testing.assert_array_equal(left[col],right[col])
                assert left.index.equals(right.index) and len(left)==768
                for col in ("omission","observed_union_omission"):
                    np.testing.assert_allclose(left[col],right[col],atol=3e-5,rtol=2e-5)
                diff=left[list(METRICS)]-right[list(METRICS)]
                effects.append(dict(split=split,comparison=label,parent=a,child=b,seed=seed,**diff.mean().to_dict()))
                per_seed.append(diff)
            n=len(per_seed)
            row=dict(split=split,comparison=label,pairs=n,status="COMPLETE" if n==len(SEEDS) else "INCOMPLETE_REFERENCE")
            if label=="Delta_group":
                assert n==3
            if n==3:
                means=pd.DataFrame([d.mean() for d in per_seed]).mean()
                row.update(means.to_dict())
                if split=="new_holdout":
                    d=sum(t.gated_mse for t in per_seed)/3
                    se=float(d.std(ddof=1)/np.sqrt(len(d)))
                    assert len(d)==768
                    row.update(n_origins=len(d),conditional_gated_mse_se=se,
                               conditional_lower=d.mean()-1.96*se,conditional_upper=d.mean()+1.96*se)
            summary.append(row)
    return effects,summary


def main():
    models=preflight()
    archival=pd.read_csv(HISTORY/"systems.csv")
    tables,systems,branches,parity,costs=[],[],[],[],[]
    def score_split(seed,split,data):
        ds,_,_,_,mu=data
        sample=digest(*ds.tensors)
        for arm in ARMS:
            if (seed,arm) not in models:
                continue
            p=models[seed,arm]
            start=clock()
            frame,_,checks=evaluate(p,ds,mu)
            extra,branch,errs=diagnostics(p,ds,mu)
            for k in ("origin","raw_R","raw_K"):
                np.testing.assert_array_equal(frame[k],extra[k])
            frame=frame.join(extra.drop(columns=["origin","raw_R","raw_K"]))
            key=dict(seed=seed,split=split,arm=arm)
            branches.append(branch.assign(**key))
            parity.append(dict(**key,**checks,**errs))
            costs.append(dict(**key,scoring_seconds=clock()-start))
            tables.append(frame.assign(**key))
            row=dict(**key,gate=p.gate(),n=len(ds),sample_sha=sample,**frame.drop(columns=["origin","state"]).mean().to_dict())
            systems.append(row)
            if split!="new_holdout" and arm in HIST_NAMES:
                ref=archival[(archival.seed==seed)&(archival.arm==HIST_NAMES[arm])&
                             (archival.split==("development" if split=="development" else "fresh"))].iloc[0]
                assert ref.sample_sha==sample
                err=max(abs(ref[k]-row[k]) for k in METRICS)
                assert err<=5e-6
                parity[-1]["archived_replay_max_metric_difference"]=err
            if split=="development":
                with torch.no_grad():
                    x,b,*_=next(batches(ds,cfg=p.cfg))
                    start=clock()
                    snap=p.prepare_inference()
                    costs[-1]["prepare_seconds"]=clock()-start
                    costs[-1].update(batch_n=len(x),**timing(lambda:snap(x,b,return_aux=False)))
    old=generate(4,OBSERVED,"core")[0]["test"]
    assert digest(*old[0].tensors)==read(HISTORY/"lineage.json")["fresh_samples"]
    for seed in SEEDS:
        dev=generate(4,seed,"core")[0]["test"]
        score_split(seed,"development",dev)
        score_split(seed,"observed_fresh119872019",old)
    paired(pd.concat(tables,ignore_index=True))
    # Freeze the passed replay checks and the admitted SHA list before first generation.
    write(OUT/"pre_holdout.json",dict(admitted_sha=sha(OUT/"admitted.json"),observed_checks=parity.copy(),
                                     fresh_seed=FRESH,protocol_sha=sha(OUT/"protocol.md")))
    fresh=generate(4,FRESH,"core")[0]["test"]
    sample=digest(*fresh[0].tensors)
    assert len(fresh[0])==768 and sample!=digest(*old[0].tensors)
    for seed in SEEDS:
        assert sample not in read(dest(seed)/"matching.json")["samples"].values()
        score_split(seed,"new_holdout",fresh)
    start=clock()
    origins=pd.concat(tables,ignore_index=True)
    effects,summary=paired(origins)
    for name,frame in (("systems",pd.DataFrame(systems)),("branch_metrics",pd.concat(branches)),
                       ("paired_effects",pd.DataFrame(effects)),("paired_summary",pd.DataFrame(summary)),
                       ("scoring_costs",pd.DataFrame(costs))):
        frame.to_csv(OUT/(name+".csv"),index=False)
    origins.to_csv(OUT/"origin_metrics.csv.gz",index=False)
    write(OUT/"parity.json",parity)
    write(OUT/"score_receipt.json",dict(fresh_seed=FRESH,sample_sha=sample,rows=len(origins),
                                       export_seconds=clock()-start,admitted_sha=sha(OUT/"admitted.json")))
    print(pd.DataFrame(summary).query("split=='new_holdout'").to_string(index=False))


if __name__=="__main__":
    main()

