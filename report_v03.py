"""Collect immutable measurements; never infer a score for a blocked comparison."""
import itertools
import json
import platform
import time
import subprocess
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits
from audit_v03 import OUT,V2
from development_v03 import CORE,CONTROLS
from native import write,sha
from plugin import Plugin
from settings import fingerprint
from study_v02 import MODELS,SEEDS,load_data
from time_protocol import make_origin_blocks


def read(p):return json.loads(Path(p).read_text(encoding="utf8"))
def records(df):return json.loads(df.to_json(orient="records",double_precision=15))
def git(*args):return subprocess.check_output(["git",*args],text=True).strip()


def historical():
    d=pd.read_csv("reports_v02/results.csv")
    s=pd.read_csv("reports_v02/seed_summary.csv")
    pivot=s[s.router!="direct"].pivot(index=["backbone","router","raw_or_gated"],columns="variant",values="delta_pct")
    comparisons=[]
    for mode,t in pivot.groupby(level=2):
        for k in ["single_cross","global_orth","ridge","contextual_ridge"]:
            delta=t.dynamic_orth-t[k]
            comparisons.append(dict(mode=mode,opponent=k,wins=int((delta>1e-5).sum()),ties=int((abs(delta)<=1e-5).sum()),groups=len(t),
                winning_both_below_base=int(((delta>1e-5)&(t.dynamic_orth<0)&(t[k]<0)).sum())))
    synth=pd.read_csv("reports_v02/synthetic_factorial_results.csv")
    a=synth[(synth["case"]=="core")&(synth["true_rank"]==4)&(synth["view"]=="anonymous")&(synth.method=="dynamic_orth")]
    return dict(counts=d.status.value_counts().to_dict(),comparisons=comparisons,router_rows=records(s[(s.raw_or_gated=="gated")&
                (s.variant=="dynamic_orth")&s.router.isin(["legacy","history96","combined"])]),
                core_rank4=records(a.groupby(["candidate","router"])[["mse","purity"]].mean().reset_index()))


def null_power():
    old=pd.concat([pd.read_csv("reports_v02/"+f) for f in ["null_signal_monte_carlo.csv","near_boundary_power.csv"]])
    rng=np.random.default_rng(12);base={}
    for n in [64,128,256,768]:
        for rep in range(100):
            eps=rng.normal(0,.15,(4096,16))
            for scale in [0.,.55,1.]:
                base[n,rep,scale]=np.square(eps+scale*.2/4).mean()
    old["observed_base_risk"]=[base[k] for k in zip(old.n,old.rep,old.signal_scale)]
    old["raw_test_risk"]=old.observed_base_risk-old.raw_test_gain
    old["gated_test_risk"]=old.observed_base_risk-old.gated_test_gain
    old["gated_population_gain"]=old.population_gain*old.gate
    old.to_csv(OUT/"null_power_reused.csv",index=False)
    result=old.groupby(["signal_scale","n","rule"]).agg(discover=("rank",lambda x:(x>0).mean()),gate=("gate","mean"),
        population_gain=("population_gain","mean"),gated_population_gain=("gated_population_gain","mean"),
        raw_test_risk=("raw_test_risk","mean"),gated_test_risk=("gated_test_risk","mean")).reset_index()
    result.to_csv(OUT/"null_power_summary.csv",index=False)
    return records(result)


def aggregate():
    rows=[];effects=[];costs=[];parity={};config={};dataids={};sources={}
    historical_data=historical()
    null=null_power()
    old=pd.read_csv("reports_v02/results.csv")
    for model in MODELS:
        folder,meta,ds=load_data(model)
        dataids[model]={k:meta[k] for k in ["data_sha256","backbone_commit","checkpoint_hash","native_config_id","files","splits","scale","columns","targets","scaler_mean","scaler_scale","L","H"]}
        dataids[model]["origin_hashes"]={s:fingerprint(v.origins.tolist()) for s,v in ds.items()}
        a=read(OUT/"parity_final"/(model+".json"));assert np.array_equal(a["test_origins"],ds["test"].origins)
        parity[model]=dict(historical=a,native_traversal_evidence=str(OUT/"parity"/(model+".json")),new={})
        costs.append(pd.read_csv(OUT/"parity"/(model+"_cost.csv")).assign(scope="v02_forward_replay"))
        costs.append(pd.read_csv(OUT/"real"/model/"costs.csv").assign(scope="v03_2x2"))
        for seed in SEEDS:
            p0=next(v for v in a["rows"] if v["seed"]==seed and v["router"]=="legacy")
            orig=old[(old.backbone==model)&(old.seed==seed)&(old.router=="legacy")&(old.variant=="dynamic_orth")]
            for _,rr in orig.iterrows():
                rows.append(dict(model=model,seed=seed,family="historical_anchor",method="legacy_anchor",raw_or_gated=rr.raw_or_gated,
                    base_mse=rr.base_mse,base_mae=rr.base_mae,mse=rr.plugin_mse,mae=rr.plugin_mae,relative_improvement=rr.delta_mse_pct,
                    gate=p0["gate"],gate_id=p0["gate_id"],status="OK",actual_test_windows=p0["n"],source="v02 plus full-window bound replay",
                    candidate_hash=p0["candidate_hash"],checkpoint_hash=meta["checkpoint_hash"],origin_hash=dataids[model]["origin_hashes"]))
        for run_path in sorted((OUT/"real"/model).glob("*/*/run.json")):
            root=run_path.parent;run=read(run_path);key=root.relative_to(OUT).as_posix()
            raw=read(root/"results.json");rows+=raw
            config[key]=dict(cfg=run["resolved_config"],decoder=run["decoder"],gate_bindings={},source_candidate=run["candidate_hash"],
                             discovery_id=run["discovery_id"],origin_hash=run["origin_hash"])
            for m in (*CORE,"shuffled"):
                p=Plugin.load(root/(m+".pt"),expected=meta)
                config[key]["gate_bindings"][m]=dict(record=p.selection,stage=p.stage,geometry=p.meta["geometry_version"],
                    architecture=p.frame_policy,sha=sha(root/(m+".pt")),support=p.support.tolist(),block_support=p.block_support.tolist())
            config[key]["control_bindings"]=read(root/"controls.json")
            parity[model]["new"][key]=read(root/"parity.json")
            z=np.load(root/"paired_losses.npz")
            assert np.array_equal(z["origins"],ds["test"].origins)
            blocks=make_origin_blocks(z["origins"],meta["splits"]["test"]["start"],meta["splits"]["test"]["stop"],96,96)
            for mode,k in [("raw",2),("gated",4)]:
                for tag,parent,child in [
                    ("add_heads_global","global_single_cross","global_multi"),("add_heads_routed","routed_single_cross","dynamic_multi"),
                    ("route_single","global_single_cross","routed_single_cross"),("route_multi","global_multi","dynamic_multi")]:
                    delta=z[parent][:,k]-z[child][:,k]
                    effects.append(dict(model=model,seed=run["seed"],family=run["family"],mode=mode,effect=tag,
                        parent=parent,child=child,mean_mse_reduction=float(delta.mean()),block_reductions=[float(delta[ix].mean()) for ix in blocks],
                        block_count=len(blocks),block_sizes=[len(ix) for ix in blocks],origins=run["origin_hash"]["test"]))
    for model,seed in itertools.product(MODELS,SEEDS):
        for method,status,reason in [("gain_supervised_router","BLOCKED_INSUFFICIENT_CALIBRATION","no independent R_fit/R_stop/G_confirm"),
            ("confirmed_local_policy","BLOCKED_INSUFFICIENT_CALIBRATION","no eligible external confirmation/final interval"),
            ("block_uncertainty_deployment","INSUFFICIENT_BLOCK_SUPPORT","7 distinct G origin blocks; minimum 8")]:
            rows.append(dict(model=model,seed=seed,family="unconfirmed",method=method,status=status,failure_reason=reason))
    cost=pd.concat(costs,ignore_index=True)
    df=pd.DataFrame(rows)
    df["dataset"]="ETTh1";df["H"]=96
    df["protocol"]="observed_development_labeled_posthoc"
    df["code_snapshot"]=[a["source_files"]["plugin.py"] if f=="historical_anchor" else "98b9518" for f in df.family]
    df["inference_method_version"]="v03"
    for i,r in df.iterrows():
        if r.status!="OK":continue
        family=r.family
        if family!="historical_anchor":
            entry=cost[(cost.model==r.model)&(cost.seed==r.seed)&(cost.family==r.family)&(cost.method==r.method)&(cost.path=="prediction_only")]
            if len(entry)!=1:raise ValueError("unmatched timed path")
            timing=entry.iloc[0]
            df.loc[i,"deployed_ms"]=timing.ms;df.loc[i,"deployed_relative_to_base"]=timing.relative
            df.loc[i,"shared_candidate_fit_count"]=int(family!="legacy" and r.method not in ("direct","frozen_base"))
            if r.method in ("direct","frozen_base"):
                df.loc[i,"train_count"]=0
                df.loc[i,"train_seconds"]=0.
            if r.method in CONTROLS:df.loc[i,"control_network_retrained"]=False
        rr=dataids[r.model]
        df.loc[i,"test_origin_sha"]=rr["origin_hashes"]["test"]
    df.to_csv(OUT/"results.csv",index=False);write(OUT/"results.json",records(df))
    good=df[df.status=="OK"]
    summary=good.groupby(["model","family","method","raw_or_gated"]).agg(
        seeds=("seed","size"),mean_mse=("mse","mean"),mean_mae=("mae","mean"),mean_delta_pct=("relative_improvement","mean"),
        sample_sd_pct=("relative_improvement","std"),mean_local_execution=("local_execution","mean")).reset_index()
    summary.to_csv(OUT/"seed_summary.csv",index=False)
    pd.DataFrame(effects).to_csv(OUT/"paired_effects.csv",index=False)
    write(OUT/"paired_effects.json",effects)
    cost.to_csv(OUT/"costs.csv",index=False)
    parity["new_reason_checks"]=read(OUT/"p2_route_checks.json")
    parity["direct_and_ridge_selection_checks"]=read(OUT/"control_bindings.json")
    write(OUT/"forward_parity.json",parity);write(OUT/"resolved_configs.json",config)
    pre=read(OUT/"p0_regressions.json");pre["v02_file_audit"]=historical_data
    pre["legacy_replay"]=dict(cells=sum(len(parity[m]["historical"]["rows"]) for m in MODELS),
        max_score_error=max(v["legacy_replay_error"] for m in MODELS for v in parity[m]["historical"]["rows"]),
        max_reselection_delta=max(v["explicit_selection_error"] for m in MODELS for v in parity[m]["historical"]["rows"]),
        reason_or_rank_mismatch=sum(v["state_rank_reason_mismatches"] for m in MODELS for v in parity[m]["historical"]["rows"]))
    write(OUT/"p0_regressions.json",pre)
    paths=["time_protocol.py","analysis_v02.py","confirmation.py","experiment.py","plugin.py","study_v02.py","audit_v03.py",
           "blocks_v03.py","mechanism_v03.py","development_v03.py","gain_actions.py","router_parity_v03.py","verify_controls_v03.py","stability_v03.py","report_v03.py"]
    sources={p:sha(Path(p)) for p in paths}
    write(OUT/"provenance.json",dict(reference="09faee7f9179f5fd1664620aa092911b0761acaf",data=dataids,
        experiment_source_snapshots=dict(native_and_old_parity="490af5f (unchanged native loader; default FP32 candidate computation)",
            synthetic_training="aaf44ce",real_forward="98b9518",control_binding_and_action_replay="see final source digests"),
        reporting_head=git("rev-parse","HEAD"),file_hashes=sources,source_identity_scope="reconstructed from local commit history and exact saved artifacts",
        elapsed_seconds_since_protocol_commit=time.time()-float(git("show","-s","--format=%ct","6ed4f67")),wall_time_scope="implementation, experiments and audit since initial protocol lock",
        hardware=torch.cuda.get_device_name(),torch=str(torch.__version__),python=sys.version,platform=platform.platform(),
        native_train_count=0,native_test_traversals_per_checkpoint=1,C_decision=read(OUT/"expansion_decision.json"),
        upstream_data_usage=dict(base_train=[[0,8640]],base_early_stop=[[8640,11520]],candidate_train=[[8640,10080]],candidate_stop=[[10800,11520]],
          router_train=[],router_unlabeled_fit=[[8640,10080]],router_select=[],geometry_discovery=[[10080,10800]],scheme_selection=[[10800,11520],[11520,14400]],
          observed_development=[[11520,14400]],independent_R_fit=None,independent_G_confirm=None,independent_final=None),
        synthetic_originals=read(OUT/"mechanism_training.json"),null_evidence="Reused v02 independent-stream gains; reconstructed observed base risk with stream 12",
        timing="same device/float32/native select batch; 4 warmups + 12 synchronized repeats; per-path memory reset; other system activity uncontrolled"))
    for pth in (OUT/"real").glob("*/*/*/run.json"):
        rr=read(pth); folder=pth.parent
        if rr["family"]=="fixed_dct":
            cp=torch.load(folder/"frozen_encoder_dct.pt",weights_only=True,map_location="cpu")
            info=dict(fit_epochs=len(cp["trace"]),seconds=cp["seconds"],encoder_sha=cp["encoder_sha"],head_sha=sha(folder/"frozen_encoder_dct.pt"))
            write(folder/"head_training.json",info)
    print(df.status.value_counts().to_dict(),len(cost),"timed paths",flush=True)

if __name__=="__main__":
    torch.set_num_threads(2)
    with threadpool_limits(limits=1):aggregate()
