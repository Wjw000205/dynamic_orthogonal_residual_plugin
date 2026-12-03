"""Collect paired evidence. Archived and new costs always have separate columns."""
import json
import math
import platform
import subprocess
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from evaluate_v04 import OUT, OLD, METHODS, SEEDS
from native import sha, write
from plugin import Plugin
from settings import fingerprint
from study_v02 import tensor_hash

KEYS=["model","seed","family","method","fixture"]
MODELS=["DLinear","OLinear","PatchTST"]


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def gather(file):
    return [row for m in MODELS for row in read(OUT/"bench"/m/file)]


def paired_science():
    rows=pd.DataFrame(read(OUT/"mechanism_results.json")).query("status=='OK'")
    pairs=[]
    def add(a,b,axis,mode):
        metric=mode+"_mse"
        pairs.append(dict(seed=a.seed,axis=axis,mode=mode,parent=a.decoder+"/"+a.condition,child=b.decoder+"/"+b.condition,
                          parent_mse=a[metric],child_mse=b[metric],mse_reduction=a[metric]-b[metric],
                          net_pp=100*(a[metric]-b[metric])/a.base_mse,signal_error_reduction=a.plugin_signal_error-b.plugin_signal_error if mode=="raw" else None))
    for seed,g in rows.groupby("seed"):
        for _,pair in g.groupby("condition"):
            d=pair.set_index("decoder",drop=False)
            if len(d)==2:
                for mode in (("raw","gated") if d.iloc[0].condition in METHODS else ("raw",)):
                    add(d.loc["scalar"],d.loc["dct"],"decoder",mode)
        for _,p in g.groupby("decoder"):
            p=p.set_index("condition",drop=False)
            for a,b in [("K0","K1_multi"),("K1_multi","K2"),("K2","K3"),("K1_multi","K3"),
                        ("K1_routed_cross","K1_multi"),("K1_global_cross","K1_routed_cross")]:
                for mode in (("raw","gated") if a in METHODS and b in METHODS else ("raw",)):
                    add(p.loc[a],p.loc[b],"frame_or_assignment",mode)
    pd.DataFrame(pairs).to_csv(OUT/"paired_effects.csv",index=False)
    return rows


def costs():
    raw=pd.DataFrame(gather("costs.json"))
    prep=pd.DataFrame(gather("prepare.json"))
    raw.to_csv(OUT/"inference_costs.csv",index=False)
    prep.to_csv(OUT/"prepare_costs.csv",index=False)
    vals=[]
    for key,part in raw.groupby(KEYS):
        identity=dict(zip(KEYS,key))
        sub=prep
        for k,v in identity.items():
            sub=sub[sub[k]==v]
        for path in ("prediction_only","full_aux"):
            tmp=part[part.path==path].pivot(index="round",columns="mode",values="ms")
            assert len(tmp)==5 and tmp.notna().all().all() and len(sub)==5
            a,p=tmp.audit.median(),tmp.prepared.median()
            base=part.query("mode=='base'").ms.median()
            t=sub.ms.median()
            vals.append(dict(**identity,path=path,batch=part.batch.iloc[0],audit_ms=a,prepared_ms=p,saved_ms=a-p,
                             saved_pct=100*(1-p/a),median_round_difference_ms=(tmp.audit-tmp.prepared).median(),
                             audit_min=tmp.audit.min(),audit_max=tmp.audit.max(),prepared_min=tmp.prepared.min(),prepared_max=tmp.prepared.max(),
                             base_ms=base,audit_over_base=a/base,prepared_over_base=p/base,prepare_ms=t,
                             break_even_batches=math.floor(t/(a-p))+1 if a>p else None,
                             prepare_peak_increment_bytes=sub.peak_increment.median(),status="OK"))
    agg=pd.DataFrame(vals)
    agg.to_csv(OUT/"cost_summary.csv",index=False)
    par=gather("parity.json")
    write(OUT/"inference_parity.json",dict(artifacts=par,atol=3e-5,rtol=2e-5,archive_score_atol=5e-6,
        native_verification="v04 cache/checkpoint hashes and first native batch per model; v03 full-origin native/cache parity reused",
        historical_native_sha=sha(OLD/"forward_parity.json")))
    write(OUT/"snapshot_manifest.json",gather("snapshots.json"))
    return agg


def real_pairs(timing):
    records=[]
    historic=pd.read_csv(OLD/"costs.csv").query("scope=='v03_2x2' and path=='prediction_only'")
    effects=pd.read_csv(OLD/"paired_effects.csv").query("effect=='route_single'")
    source=pd.read_csv(OLD/"results.csv")
    timings=timing.query("not fixture and path=='prediction_only'")
    for (model,seed,family),g in source[source.method.isin(["global_single_cross","routed_single_cross"])].groupby(["model","seed","family"]):
        folder=OLD/"real"/model/str(seed)/family
        run=read(folder/"run.json")
        manifest=read(Path("reports")/f"ETTh1_{model}_96"/"cache/manifest.json")
        provenance=read(OLD/"provenance.json")["data"][model]
        assert manifest["checkpoint_hash"]==provenance["checkpoint_hash"]==run["checkpoint_hash"]
        paths=["global_single_cross","routed_single_cross"]
        rank=[]
        for name in paths:
            module=Plugin.load(folder/(name+".pt"),expected=manifest)
            assert tensor_hash(module.experts)==run["candidate_hash"]
            assert module.frame_policy==("global" if name.startswith("global") else "routed")
            rank.append(module.cfg.rank_cap)
        assert rank[0]==rank[1]==run["resolved_config"]["rank_cap"]
        with np.load(folder/"paired_losses.npz",allow_pickle=False) as losses:
            origins=losses["origins"]
            origin=fingerprint(origins.tolist())
            assert origin==run["origin_hash"]["test"]
            for mode,i in (("raw",2),("gated",4)):
                scores=g[g.raw_or_gated==mode].set_index("method")
                a,b=[scores.loc[name] for name in paths]
                for field in ("checkpoint_hash","candidate_hash","cache_hash","base_mse","config_hash","router_id","test_origin_sha"):
                    assert a[field]==b[field]
                delta=float((losses[paths[0]][:,i]-losses[paths[1]][:,i]).mean())
                old=effects.query("model==@model and seed==@seed and family==@family and mode==@mode").iloc[0]
                assert abs(delta-old.mean_mse_reduction)<5e-6 and old.origins==origin
                assert np.allclose([a.mse,b.mse],[losses[n][:,i].mean() for n in paths],atol=5e-6,rtol=0)
                d=dict(model=model,seed=seed,family=family,mode=mode,source="v03_observed_development",
                       checkpoint=a.checkpoint_hash,candidate=a.candidate_hash,origins=origin,n=len(origins),base_mse=a.base_mse,
                       targets=manifest["targets"],scale=manifest["scale"],rank_cap=rank[0],global_mse=a.mse,routed_mse=b.mse,
                       global_improvement_pct=a.relative_improvement,routed_improvement_pct=b.relative_improvement,
                       absolute_mse_gain=delta,dynamic_net_pp=100*delta/a.base_mse,global_gate=a.gate,routed_gate=b.gate,
                       global_ranks=a.ranks,routed_ranks=b.ranks,local_execution=b.local_execution,reason_counts=b.reason_counts,
                       global_local_execution=a.local_execution,global_reason_counts=a.reason_counts)
                ref=source.query("model==@model and seed==@seed and family==@family and method=='direct' and raw_or_gated==@mode")
                d.update(historical_direct_mse=ref.iloc[0].mse,control_network_retrained=False,
                         direct_capacity_matched=family=="legacy")
                for prefix,method in zip(("global","routed"),paths):
                    d[prefix+"_historical_v03_ms"]=historic.query("model==@model and family==@family and seed==@seed and method==@method").iloc[0].ms
                    current=timings.query("model==@model and family==@family and seed==@seed and method==@method")
                    for k in ("audit_ms","prepared_ms"):
                        d[prefix+"_v04_"+k]=None if current.empty else current.iloc[0][k]
                if d["global_v04_prepared_ms"] is not None:
                    d["v04_routing_extra_ms"]=d["routed_v04_prepared_ms"]-d["global_v04_prepared_ms"]
                records.append(d)
    ans=pd.DataFrame(records)
    ans.to_csv(OUT/"real_parent_child_summary.csv",index=False)
    return ans


def manifest():
    import scipy
    import sklearn
    src=[p for p in Path(".").glob("*.py")]
    archive=read(OUT/"artifact_audit.json")
    for path,record in archive.items():
        assert sha(Path(path))==record["sha256"]
    write(OUT/"v04_manifest.json",dict(reference="1eaa2d3abaf1a0eff585cc25460b6bd195400329",
          protocol_commit="fe8abd0",execution_head=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
          source_sha256={str(p):sha(p) for p in src},scorer="frozen-transfer-v04/1",
          torch=str(torch.__version__),numpy=np.__version__,pandas=pd.__version__,sklearn=sklearn.__version__,scipy=scipy.__version__,
          os=platform.platform(),python=platform.python_version(),gpu=torch.cuda.get_device_name() if torch.cuda.is_available() else None,
          cuda=torch.version.cuda,base_training=0,neural_training=0,optimizer_steps=0,
          v03_reuse={f:sha(OLD/f) for f in ["results.csv","costs.csv","paired_effects.csv","provenance.json","mechanism_results.csv","forward_parity.json"]},
          artifacts="artifact_audit.json",scientific_configs="resolved_configs.json",real_selected_snapshots="snapshot_manifest.json",
          synthetic_selections={str(p):sha(p) for p in (OUT/"synthetic").rglob("K1*.pt")},
          files={p.name:sha(p) for p in OUT.iterdir() if p.is_file() and p.name not in ("v04_manifest.json","science.log") and not p.name.startswith("bench_")},
          status="completed",blocked=[],omissions=["No new independent confirmation interval; all reported test effects are development.",
          "No new Direct training or neural optimization. fixed_dct Direct comparison is historical and unmatched.",
          "fixed_dct seeds 2028/2029 excluded from new real benchmark by protocol."]))


if __name__=="__main__":
    paired_science()
    real_pairs(costs())
    manifest()
