"""Assemble audit records and compute cross-seed stability on common forecast origins."""
import argparse
import itertools
import json
import subprocess
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from scipy.optimize import linear_sum_assignment
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from analysis_v02 import subspace,partition
from factorial_v02 import generate
from metrics_v02 import components,methods
from native import sha,write
from plugin import Plugin,Direct,context
from experiment import batches
from settings import fingerprint
from study_v02 import DEST,MODELS,SEEDS,load_data,DEVICE,tensor_hash,collect

def read(p):
    return json.loads(Path(p).read_text(encoding="utf8"))


def finite_records(df):
    return json.loads(df.to_json(orient="records",double_precision=15))


def visibility():
    rows=[]
    for s in SEEDS:
        for case in ("core","hidden"):
            data,_=generate(4,s,case)
            def fields(split):
                ds,truth,*_=data[split]
                x,b=ds.tensors[:2]
                return context(x,b,[0]).numpy(),truth,b[:,0,0].numpy()
            f,y,_=fields("fit")
            g,t,b=fields("test")
            scaler=StandardScaler().fit(f)
            pred=LogisticRegression(max_iter=500,random_state=s).fit(scaler.transform(f),y).predict(scaler.transform(g))
            rows.append(dict(seed=s,case=case,base_sign_accuracy=float(((b>0)==t).mean()),
                             context_supervised_probe_accuracy=float((pred==t).mean())))
    return rows


def stability():
    result=[]
    for model in MODELS:
        if not list((DEST/'runs'/model).glob('*/*/receipt.json')):
            continue
        folder,meta,data=load_data(model)
        ds=data["test"]
        target=np.stack([v[2] for v in ds])
        base=ds.base
        paths=sorted((DEST/"runs"/model/"2027").glob("*/*/plugin.pt"))
        for path in paths:
            rel=path.relative_to(DEST/"runs"/model/"2027")
            for a,b in itertools.combinations(SEEDS,2):
                ds1,ds2=[DEST/"runs"/model/str(seed)/rel.parent for seed in (a,b)]
                if not (ds2/"plugin.pt").exists() or not (ds1/"plugin.pt").exists():
                    continue
                p,q=[Plugin.load(f/"plugin.pt",expected=meta) for f in (ds1,ds2)]
                ja,jb=[np.load(f/"test_states.npy") for f in (ds1,ds2)]
                ma,mb=[np.load(f.parent/"proposals/test.npy",mmap_mode="r") for f in (ds1,ds2)]
                A,B=p.q.numpy(),q.q.numpy()
                _,order=linear_sum_assignment(torch.cdist(p.centers,q.centers).numpy())
                matching=[0]+[int(i)+1 for i in order]
                frames=[]
                for j,k in enumerate(matching):
                    u=A[j if j==0 or p.support[j]>=p.cfg.min_support else 0]
                    v=B[k if k==0 or q.support[k]>=q.cfg.min_support else 0]
                    frames.append([subspace(x,y) for x,y in zip(u,v)])
                squared=np.zeros(3)
                fixed=np.zeros(3)
                same=np.zeros(3)
                deployed=np.zeros(3)
                n=len(ja)
                for i in range(0,n,64):
                    sl=slice(i,min(i+64,n))
                    u=components(A,ja[sl],ma[sl]).astype("float64")
                    v=components(B,jb[sl],mb[sl]).astype("float64")
                    vfixed=components(B,jb[sl],ma[sl])
                    squared+=np.square(u-v).mean((2,3)).sum(0)/n
                    fixed+=np.square(u-vfixed).mean((2,3)).sum(0)/n
                    r=(target[sl]-base[sl])[:,None]
                    gu=np.sign((2*r*u-u*u).mean((2,3)))
                    gv=np.sign((2*r*v-v*v).mean((2,3)))
                    same+=(gu==gv).sum(0)/n
                    deployed+=((gu*int(p.enabled))==(gv*int(q.enabled))).sum(0)/n
                result.append(dict(model=model,router=path.parent.name,seeds=[a,b],matched=matching,
                                   matched_frames=frames,branch_output_rmse=squared**.5,
                                   common_candidate_rmse=fixed**.5,gain_sign_agreement=same,
                                   deployed_sign_agreement=deployed))
    return [{k:v.tolist() if isinstance(v,np.ndarray) else v for k,v in row.items()} for row in result]


def aggregate():
    catalogs={k:{} for k in ["routing_diagnostics","candidate_diagnostics","geometry_diagnostics","block_gain_diagnostics","explanation_diagnostics","native_parity","resolved_configs","split_audit","provenance"]}
    allrows=[]
    costs=[]
    replay=[]
    timing=[]
    baseline=pd.DataFrame(read("reports/results.json"))
    failures=list((DEST/"failures").glob("*.json"))
    for f in failures:
        allrows.append(read(f))
    checksums={}
    for model in MODELS:
        try:
            folder,meta,datasets=load_data(model)
        except (OSError,ValueError) as exc:
            catalogs["provenance"][model]=dict(status="BLOCKED_MISSING_CACHE_OR_CHECKPOINT",reason=str(exc))
            continue
        audits={k:dict(v) for k,v in meta["splits"].items()}
        stamps=np.load(folder/"cache/timestamps.npy")
        for key,dataset in datasets.items():
            a=audits[key]
            block,keep=partition(dataset.origins,a["start"],a["stop"],meta["H"],max(meta["H"],96))
            a["used_complete_target_blocks"]=len(np.unique(block[keep]))
        catalogs["split_audit"][model]=audits
        parityfile=DEST/"parity"/(model+".json")
        parity=read(parityfile) if parityfile.exists() else None
        if parity:
            costs+=parity["rows"]
            timing+=parity["control_timings"]
            catalogs["native_parity"][model]=parity
        catalogs["provenance"][model]=dict(data_sha=meta["data_sha256"],base_commit=meta["backbone_commit"],
               checkpoint_hash=meta["checkpoint_hash"],cache_hash=fingerprint(meta["files"]),files=meta["files"],
               native_config_hash=meta["native_config_id"],columns=meta["columns"],targets=meta["targets"],scale=meta["scale"])
        for path in sorted((DEST/"runs"/model).glob("*/*/receipt.json")):
            f=path.parent
            rows=read(f/"rows.json")
            artifacts={s:f/"proposals"/(s+".npy") for s in datasets}
            if not all(p.exists() for p in artifacts.values()):
                saved=next(f.glob("*/plugin.pt"))
                model_instance=Plugin.load(saved,expected=meta).to(DEVICE)
                assert tensor_hash(model_instance.experts)==rows[0]["candidate_hash"]
                collect(model_instance,datasets,f/"proposals")
            checksums[f.relative_to(DEST).as_posix()]={s:sha(path) for s,path in artifacts.items()}
            for name,expected in read(path)["files"].items():
                if sha(f/name)!=expected:
                    raise ValueError("result file changed: "+str(f/name))
            key=str(f.relative_to(DEST))
            catalogs["candidate_diagnostics"][key]=read(f/"candidate.json")
            for ff in f.glob("*/config.json"):
                k=str(ff.parent.relative_to(DEST))
                for cat,filename in [("routing_diagnostics","routing"),("resolved_configs","config"),("geometry_diagnostics","geometry"),
                                     ("explanation_diagnostics","explanation"),("block_gain_diagnostics","blocks")]:
                    catalogs[cat][k]=read(ff.with_name(filename+".json"))
                for split_diag in catalogs["routing_diagnostics"][k].values():
                    for state_diag in split_diag["state"]:
                        for group in state_diag.values():
                            rr=group["origin_range"]
                            group["origin_timestamp_range"]=[str(stamps[ix]) for ix in rr] if rr else None
            direct_art=torch.load(f/"direct.pt",weights_only=True,map_location=DEVICE)
            from settings import Config
            direct_cfg=Config(**direct_art["config"])
            direct=Direct(direct_art["width"],direct_cfg,len(meta["columns"])).to(DEVICE)
            direct.load_state_dict(direct_art["weights"])
            direct.eval()
            direct_geometry_gain=0.
            with torch.no_grad():
                for x,b,y,_ in batches(datasets["geom"],cfg=direct_cfg):
                    delta=direct(x,b,meta["target_indices"])[:,0].double()
                    direct_geometry_gain+=float((2*(y.double()-b.double())*delta-delta.square()).mean())*len(x)/len(datasets["geom"])
            execution={}
            proposals=np.load(artifacts["test"],mmap_mode="r")
            for ff in f.glob("*/plugin.pt"):
                p=Plugin.load(ff,expected=meta)
                state=np.load(ff.with_name("test_states.npy"))
                controls=methods(p.calibration["banks"],p.calibration["ridge"])
                for method,bank in controls.items():
                    local=(state!=0) if method not in ("global_orth","frozen_base","ridge") else np.zeros(len(state),bool)
                    nonzero=[]
                    for i in range(0,len(state),64):
                        v=components(bank,state[i:i+64],proposals[i:i+64]).sum(1)
                        nonzero.append((v!=0).any((1,2)))
                    nz=np.concatenate(nonzero)
                    execution[ff.parent.name,method]=(float((local&nz).mean()),float((~local&nz).mean()),float((~nz).mean()))
            for row in rows:
                if row.get("router"):
                    cfg=read(f/row["router"]/"config.json")
                    row["router_config"]=fingerprint({k:cfg[k] for k in ("context_window","prototypes","ood_quantile","min_support","seed")})
                    row["geometry_config"]=fingerprint({k:cfg[k] for k in ("penalty","pseudocount","refine_steps","rank_cap","filter_geometry_ood","geometry_dtype","block_length","min_blocks","bootstrap","random_control_stream")})
                if row.get("router")=="legacy" and row["variant"] in ["global_orth","dynamic_orth","single_cross","single_local","single_long","random_orth","residual_pca","contextual_ridge","ridge","shuffled_context","expert_assignment_swap","frozen_base"]:
                    name={"contextual_ridge":"contextual_ensemble","ridge":"candidate_ensemble","frozen_base":"base_only"}.get(row["variant"],row["variant"])
                    old=baseline[(baseline.backbone==model)&(baseline.H==96)&(baseline.plugin_variant==name)&
                              (baseline.plugin_seed==row["seed"])&(baseline.raw_or_gated==row["raw_or_gated"])].iloc[0]
                    replay.append(dict(model=model,seed=row["seed"],variant=name,mode=row["raw_or_gated"],
                        mse_error=float(abs(old.plugin_mse-row["plugin_mse"])),mae_error=float(abs(old.plugin_mae-row["plugin_mae"])),
                        gate_equal=bool(old.selection_enabled==row["gate"])))
                if row["variant"]!="direct":
                    if row["candidate_family"]=="legacy":
                        row["reused_candidate_load_seconds"]=row["train_seconds"]
                        row["train_seconds"]=0.
                    row["training_time_scope"]="candidate gradient training; shared across geometries"
                row["available_interval_blocks"]=row["complete_blocks"]
                row["complete_blocks"]={k:a["used_complete_target_blocks"] for k,a in audits.items()}
                if row["variant"]=="direct":
                    row["calibration_gain"]=direct_geometry_gain if row["raw_or_gated"]=="raw" or row["gate"] else 0.
                    row["calibration_gain_scope"]="G windows included in direct training"
                rule=row.get("router")
                method=row["variant"]
                row["experiment_id"]={"legacy":{"dynamic_orth":"legacy_dynamic","global_orth":"legacy_global","single_cross":"legacy_single_cross"},
                    "history96":{"dynamic_orth":"router_history96"}}.get(rule,{}).get(method,
                    rule if method=="dynamic_orth" else str(rule or row["candidate_family"])+"/"+method)
                if row["status"]=="OK":
                    row["test_gain"]=row["base_mse"]-row["plugin_mse"]
                    if (rule,method) in execution:
                        active=row["raw_or_gated"]=="raw" or row["gate"]
                        local,global_rate,zero=execution[rule,method] if active else (0.,0.,1.)
                        row.update(local_execution=local,global_execution=global_rate,actual_zero_rate=zero)
                        if row.get("ranks") is not None:
                            row["deployed_bank_ranks"]=row["ranks"] if active else np.zeros_like(row["ranks"]).tolist()
                    timing_row=next((t for t in timing if t["model"]==model and t["family"]==row["candidate_family"] and
                                     t["seed"]==row["seed"] and t["router"]==rule and t["method"]==method),None)
                    if timing_row:
                        seconds=timing_row["seconds"]
                        base_time=timing_row["native_seconds"]
                        effective=seconds if row["raw_or_gated"]=="raw" or row["gate"] else base_time
                        row.update(matched_native_seconds=base_time,raw_pipeline_seconds=seconds,
                                   timing_batch=timing_row["batch"],pipeline_seconds=effective,latency_multiplier=effective/base_time,
                                   timing_scope="measured full control" if effective==seconds else "measured base-only path for closed gate")
                if row['status']!='OK':
                    row['train_seconds']=None
                allrows.append(row)
    catalogs["provenance"]["execution"]=dict(real_code_commits=sorted({r["code_commit"] for r in allrows if "code_commit" in r}),
          real_source_digests=sorted({r["code_hash"] for r in allrows if "code_hash" in r}),
          factorial_commits=sorted({read(p)["code"]["code_commit"] for p in (DEST/"factorial").glob("*.json")}),
          device=str(DEVICE),torch_version=str(torch.__version__),cuda=torch.version.cuda,proposal_files=checksums,
          protocol="Official val used by backbone selection; observed ETTh1 test reused only as development data")
    df=pd.DataFrame(allrows)
    for k,v in catalogs.items():
        if k=="explanation_diagnostics":
            v["cross_seed_stability"]=stability()
        write(DEST/(k+".json"),v)
    write(DEST/"legacy_replay.json",replay)
    ok=df[df.status=="OK"].copy()
    ok["router"]=ok.router.fillna("direct")
    summary=ok.groupby(["backbone","candidate_family","router","variant","raw_or_gated"]).agg(
        seeds=("seed","size"),delta_pct=("delta_mse_pct","mean"),delta_sd=("delta_mse_pct","std"),mse=("plugin_mse","mean"),
        mae=("plugin_mae","mean"),local_rate=("local_execution","mean"),test_gain=("test_gain","mean")).reset_index()
    write(DEST/"results.json",finite_records(df))
    df.to_csv(DEST/"results.csv",index=False)
    summary.to_csv(DEST/"seed_summary.csv",index=False)
    pd.DataFrame(costs).to_csv(DEST/"costs.csv",index=False)
    pd.DataFrame(timing).to_csv(DEST/"control_costs.csv",index=False)
    write(DEST/"context_visibility.json",visibility())
    if (not failures and len(replay)!=3*3*12*2) or max((v["mse_error"] for v in replay),default=0.)>5e-6:
        raise AssertionError("legacy replay mismatch or incomplete (see legacy_replay.json)")
    if failures:
        print("Recorded failures",failures)
    print("validated rows",len(df),"legacy replay cells",len(replay),flush=True)

if __name__=="__main__":
    torch.set_num_threads(2)
    with threadpool_limits(limits=1):
        aggregate()
