"""Score only preselected artifacts. Aggregate paired errors per origin before uncertainty."""
from pathlib import Path
import numpy as np
import pandas as pd
import torch

from adapt_v05 import SEEDS,read
from diagnose_independence import OUT,FRESH,baseline
from evaluate_v04 import digest
from evaluate_v06 import timing
from experiment import DEVICE,batches
from factorial_v02 import generate
from fit_independence import ARMS,folder
from fit_cap1_control import frozen
from native import sha,write
from plugin import Plugin
from score_coefficient_readout import evaluate
from train_v06 import clock

COMPARISONS=(("shared","private"),("wide","private"),("shared","wide"),
             ("cap1","private"),("v05","private"))
METRICS=["gated_mse","raw_mse","gated_mae","raw_mae"]


def open_models():
    models,artifacts,training=[],[],[]
    for seed in SEEDS:
        baseline_model,basepath=baseline(seed)
        base=read(Path(f"reports_cap1_control/runs/{seed}/cap1_fixed/matching.json"))
        legacy=Path(f"reports_v05/runs/{seed}/dct/SPACE_MATCHED.pt")
        paths=dict(shared=basepath,private=folder(seed,"private")/"selected.pt",
                   wide=folder(seed,"wide")/"selected.pt",cap1=Path(f"reports_cap1_control/runs/{seed}/cap1_fixed/selected.pt"),v05=legacy)
        assert sha(legacy)==base["source_sha"] and sha(basepath)==base["cap6_selected"]
        snapshots=[]
        for arm,path in paths.items():
            model=Plugin.load(path).to(DEVICE)
            assert model.stage.startswith("SELECTED_") and model.selection["dependencies"]==model.dependency_id()
            row=dict(seed=seed,arm=arm,path=path.as_posix(),sha=sha(path),gate=model.gate(),selection=model.selection["id"],
                     dependency=model.dependency_id(),config=model.cfg.digest)
            if arm!="v05":
                best=path.with_name("best.pt")
                selection=read(path.with_name("selection.json"))
                assert sha(best)==selection["best_sha"]==read(path.with_name("receipt.json"))["best_sha"]
                assert row["sha"]==selection.get("selected_sha",selection.get("sha")) and selection["selection"]==model.selection
                bundle=torch.load(best,map_location="cpu",weights_only=True)
                assert bundle["model"]["dependency"]==model.dependency_id()
                rec=bundle["training"]
                assert rec["epochs"]==100 and rec["steps"]==2400 and rec["batch_order"]==base["batch_order"]
                if arm in ARMS:
                    assert rec["sources"]["protocol_sha"]==sha(OUT/"protocol.md")
                    assert rec["sources"]["encoded_hashes"]==base["encoded_hashes"]
                    assert frozen(model)==frozen(baseline_model) and not any(rec["state_updates"])
                training.append(dict(seed=seed,arm=arm,best_sha=sha(best),checkpoint_epoch=rec["best_epoch"],
                    select_raw=rec["best_select"],initial_sha=rec["initial_shared"],batch_order=rec["batch_order"],
                    optimizer_steps=rec["steps"],new_steps=rec["steps"] if arm in ARMS else 0,
                    trainable=rec["optimizer_participating_parameters"],predictor_parameters=sum(v.numel() for v in model.predictor.parameters()),
                    frozen_encoder=sum(v.numel() for v in model.experts.parameters()),fixed_rotation_entries=sum(v.numel() for v in model.rotations),
                    peak_allocated_bytes=rec["peak_gpu_allocated"],train_s=rec["train_seconds"],validation_s=rec["validation_seconds"]))
            else:
                assert sha(path)==read(path.with_suffix(".json"))["new_checkpoint_sha"]
            artifacts.append(row)
            snapshots.append((arm,model))
        models.append((seed,snapshots))
    lock=OUT/"admitted.json"
    if lock.exists():
        assert read(lock)==artifacts
    else:
        write(lock,artifacts)
    return models,training


def summarize(origins):
    pairs,conditional=[],[]
    for split,data in origins.groupby("split"):
        for left,right in COMPARISONS:
            diffs=[]
            for seed,group in data.groupby("seed"):
                a,b=[group[group.arm==name].set_index("origin").sort_index() for name in (left,right)]
                assert a.index.equals(b.index) and len(a)==768
                np.testing.assert_array_equal(a[["state","raw_R","base_mse"]],b[["state","raw_R","base_mse"]])
                np.testing.assert_allclose(a.omission,b.omission,atol=3e-5,rtol=2e-5)
                delta=a[METRICS]-b[METRICS]
                pairs.append(dict(split=split,left=left,right=right,seed=seed,**delta.mean().to_dict()))
                diffs.append(delta)
            assert len(diffs)==3
            delta=sum(diffs)/3
            for metric in METRICS:
                d=delta[metric]
                row=dict(split=split,left=left,right=right,metric=metric,mean=d.mean())
                if split=="fresh":
                    se=d.std(ddof=1)/np.sqrt(len(d))
                    row.update(conditional_se=se,lower=d.mean()-1.96*se,upper=d.mean()+1.96*se,n_origins=len(d))
                conditional.append(row)
    return pd.DataFrame(pairs),pd.DataFrame(conditional)


@torch.no_grad()
def main():
    models,training=open_models()
    fresh=generate(4,FRESH,"core")[0]["test"]
    windows,branches,costs,checks,systems=[],[],[],[],[]
    archived=pd.read_csv("reports_cap1_control/systems.csv")
    for seed,models_for_seed in models:
        dev=generate(4,seed,"core")[0]["test"]
        for arm,model in models_for_seed:
            x,b,*_=next(batches(dev[0],cfg=model.cfg))
            start=clock()
            snap=model.prepare_inference()
            prepare=clock()-start
            latency=timing(lambda:snap(x,b,return_aux=False))
            costs.append(dict(seed=seed,arm=arm,cached_base=True,batch=len(b),prepare_s=prepare,**latency))
            for split,samples in (("development",dev),("fresh",fresh)):
                ds,_,_,_,mu=samples
                start=clock()
                df,bs,errors=evaluate(model,ds,mu)
                elapsed=clock()-start
                key=dict(seed=seed,arm=arm,split=split)
                windows.append(df.assign(**key))
                branches.extend(dict(**key,**branch) for branch in bs)
                row=dict(**key,gate=model.gate(),sample_sha=digest(*ds.tensors),score_s=elapsed,
                         **df.drop(columns=["origin","state"]).mean().to_dict())
                row["executed_K"]=row["raw_K"]*int(row["gate"])
                row["executed_R"]=row["raw_R"]*int(row["gate"])
                if split=="development" and arm in ("shared","cap1","v05"):
                    name={"shared":"cap6_fixed","cap1":"cap1_fixed","v05":"v05_space"}[arm]
                    ref=archived[(archived.seed==seed)&(archived.arm==name)&(archived.split==split)].iloc[0]
                    assert ref.sample_sha==row["sample_sha"]
                    err=max(abs(row[k]-ref[k]) for k in METRICS)
                    assert err<=5e-6
                    errors["archive_mean_replay"]=err
                checks.append(dict(**key,**errors))
                systems.append(row)
    origins=pd.concat(windows,ignore_index=True)
    effects,summary=summarize(origins)
    origins.to_csv(OUT/"origin_metrics.csv.gz",index=False)
    for name,rows in (("systems",systems),("component_scores",branches),("timing",costs),("training",training),
                      ("paired_effects",effects),("paired_summary",summary)):
        pd.DataFrame(rows).to_csv(OUT/(name+".csv"),index=False)
    write(OUT/"score_checks.json",dict(fresh_seed=FRESH,data_sha=digest(*fresh[0].tensors),parity=checks))
    print(summary[(summary.split=="fresh")&(summary.metric=="gated_mse")].to_string(index=False))


if __name__=="__main__":
    main()
