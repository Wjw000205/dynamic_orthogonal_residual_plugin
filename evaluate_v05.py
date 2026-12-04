"""Score saved systems on the complete, observed synthetic development split."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch

from adapt_v05 import (OUT,V4,SEEDS,HEADS,GROUPS,read,src_path,run_dir,frozen_ids,checked_source)
from checks_v05 import outputs,analyze
from experiment import DEVICE
from factorial_v02 import generate
from native import sha,write
from plugin import Plugin
from study_v02 import tensor_hash


def save_rows(name,rows):
    write(OUT/(name+".json"),rows)
    pd.DataFrame(rows).to_csv(OUT/(name+".csv"),index=False)


def main():
    results=[]; branches=[]; states=[]; checks=[]; parities=[]; examples=[]
    audits=[]; frozen=[]; decisions=[]; gradients=[]; traces=[]; replays=[]; pairs=[]
    old=read(V4/"mechanism_results.json")
    for seed in SEEDS:
        data,_=generate(4,seed,"core")
        ds,_,_,_,mu=data["test"]
        for kind in ("scalar","dct"):
            common=dict(seed=seed,decoder=kind,method="fixed_geometry_head_adaptation")
            dest=run_dir(seed,kind)
            if (dest/"blocked.json").exists():
                info=read(dest/"blocked.json")
                results.extend(dict(**common,group=g,**info) for g in ("REF_ORIGINAL",*GROUPS))
                continue
            source,origin=checked_source(seed,kind,data)
            src=read(dest/"source.json")
            assert all(src[k]==v for k,v in origin.items())
            audits.append(dict(**common,**src))
            summary={}
            train_records={}
            ref_ids=None
            for group in ("REF_ORIGINAL",*GROUPS):
                key=dict(**common,group=group)
                if group=="REF_ORIGINAL":
                    p=source
                    path=src_path(seed,kind)
                    record=dict(status="OK",epochs=0,steps=0,seconds=0.,best_epoch=None,
                                per_head_updates=[0]*3,per_epoch_supervised=[0]*3)
                else:
                    record=read(dest/(group+".json"))
                    if record["status"]!="OK":
                        results.append(dict(**key,status=record["status"],failure_reason=record.get("reason")))
                        continue
                    path=dest/(group+".pt")
                    assert sha(path)==record["new_checkpoint_sha"]
                    p=Plugin.load(path).to(DEVICE)
                    assert frozen_ids(p)==frozen_ids(source)
                    assert tensor_hash(p.experts)==record["lineage"]["current_candidate_id"]
                    assert p.meta["adaptation"]==record["lineage"] and p.selection==record["selection"]
                    train_records[group]=record
                    gradients.append(dict(**key,**record["gradient_checks"]))
                    traces.extend(dict(**key,**row) for row in record["trace"])
                out,parity=outputs(p,ds)
                parities.append(dict(**key,**parity))
                row=dict(**key,status="OK",epochs=record["epochs"],best_epoch=record["best_epoch"],
                         steps=record["steps"],training_seconds=record["seconds"],checkpoint=path.as_posix(),
                         candidate_id=tensor_hash(p.experts),frame_content_id=src["frame_content_id"],
                         source_discovery_id=src["source_discovery_id"],selection_id=p.selection["id"],gate=p.gate(),
                         snapshot_id=parity["snapshot_id"],evaluation="observed synthetic development")
                metrics={}
                for mode in ("raw","gated"):
                    s,b,g,c,fig=analyze(out,mu,mode)
                    metrics[mode]=s
                    row.update({mode+"_"+k:v for k,v in s.items()})
                    for i,branch in enumerate(b):
                        branches.append(dict(**key,mode=mode,fit_supervised_per_epoch=record["per_epoch_supervised"][i],
                            updates=record["per_head_updates"][i],**branch))
                    states.extend(dict(**key,mode=mode,**item) for item in g)
                    checks.append(dict(**key,mode=mode,**c))
                    if mode=="gated":
                        examples.extend(dict(**key,**item) for item in fig)
                results.append(row)
                summary[group]=row
                ids=(metrics["raw"]["rank_id"],metrics["raw"]["route_id"],metrics["raw"]["space_omission"])
                if group=="REF_ORIGINAL":
                    ref_ids=ids
                    original=next(v for v in old if (v["seed"],v["decoder"],v["condition"])==(seed,kind,"K1_multi"))
                    errs={k:abs(row[k]-original[k]) for k in ("raw_mse","raw_mae","gated_mse","gated_mae")}
                    assert max(errs.values())<5e-6 and p.selection["id"]==original["selection"]["id"]
                    replays.append(dict(**key,**errs,archived_raw=original["raw_mse"],replayed_raw=row["raw_mse"],old_selection_retained=True))
                else:
                    assert ids==ref_ids
                frozen.append(dict(**key,before=frozen_ids(source),after=frozen_ids(p),exact=True,
                                   raw_rank_id=ids[0],route_id=ids[1],space_omission=ids[2]))
                decisions.append(dict(**key,best_epoch=record["best_epoch"],gate=p.gate(),snapshot_id=parity["snapshot_id"],
                                      binding=p.selection,source_discovery_id=src["source_discovery_id"]))
            if all(g in train_records for g in GROUPS):
                full,space=[train_records[g] for g in GROUPS]
                for field in ("trainable","allowed","epochs","steps","per_head_updates","per_epoch_supervised",
                              "batch_order_id","dropout_end_id","frozen_before","frozen_after"):
                    assert full[field]==space[field],field
                for a,b in [GROUPS,("REF_ORIGINAL","FULL_MATCHED"),("REF_ORIGINAL","SPACE_MATCHED")]:
                    parent,child=summary[a],summary[b]
                    for mode in ("raw","gated"):
                        def diff(k): return parent[mode+"_"+k]-child[mode+"_"+k]
                        pairs.append(dict(**common,parent=a,child=b,mode=mode,mse_reduction=diff("mse"),
                            mae_reduction=diff("mae"),coefficient_error_reduction=diff("coefficient_error"),
                            omission_reduction=diff("space_omission"),noise_cross_reduction=diff("noise_cross"),
                            observed_space_loss_reduction=diff("space_loss")))
    for name,rows in [("results",results),("training_traces",traces),("paired_effects",pairs),("branch_metrics",branches),
                      ("state_usage",states),("reference_replay",replays)]:
        save_rows(name,rows)
    for name,rows in [("space_checks",checks),("forward_parity",parities),("artifact_audit",audits),("frozen_state_checks",frozen),
                      ("checkpoint_selection",decisions),("loss_gradient_equivalence",gradients),("figure_samples",examples)]:
        write(OUT/(name+".json"),rows)
    print("systems",len(results),"OK",sum(r["status"]=="OK" for r in results),"paired rows",len(pairs))


if __name__=="__main__":
    main()
