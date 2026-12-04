"""Verify released bundles, budget, paired origins and estimate only explicitly counted MACs."""
import gc
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from adapt_v05 import SEEDS,read
from component_v06 import ComponentPlugin
from evaluate_v04 import digest
from experiment import DEVICE,batches
from factorial_v02 import generate
from native import write,sha
from plugin import Plugin
from study_v02 import tensor_hash
from train_v06 import OUT,clock,folder,source
from evaluate_v06 import timing


@torch.no_grad()
def main():
    pairs=[]; memory=[]; cached=[]; oldchecks=[]; latency=[]; total=0
    old=read(Path("reports_v05/results.json"))
    for kind in ("scalar","dct"):
        rows=[r for r in old if r["decoder"]==kind and r["group"]!="REF_ORIGINAL"]
        for group in ("FULL_MATCHED","SPACE_MATCHED"):
            keep=[r for r in rows if r["group"]==group]
            oldchecks.append(dict(decoder=kind,group=group,mean_mse=np.mean([r["raw_mse"] for r in keep]),
                                  mses_by_seed={r["seed"]:r["raw_mse"] for r in keep}))
    oldbranch=pd.read_csv("reports_v05/branch_metrics.csv")
    assert oldbranch.query("decoder=='dct' and head=='local'").active_n.sum()==0
    for seed in SEEDS:
        parent,parent_sha=source(seed)
        data=generate(4,seed,"core")[0]
        ref=ComponentPlugin.from_legacy(parent,6).eval()
        _,_,_,_=data["test"][0].tensors
        t=clock()
        encode_time=0.;cache_bytes=0
        for split in ("fit","select"):
            chunks=[]
            for x,b,y,_ in batches(data[split][0],cfg=parent.cfg):
                start=clock()
                c,q,j,*_=ref.encode(x,b)
                encode_time+=clock()-start
                chunks.append((c,q,j,b,y))
            packed=[torch.cat(parts) for parts in zip(*chunks)]
            cache_bytes+=sum(v.numel()*v.element_size() for v in packed)
            del chunks,packed
        cached.append(dict(seed=seed,scope="post_run_measurement_fit_and_select",device=str(DEVICE),
                           total_wall_seconds=clock()-t,encoding_seconds=encode_time,payload_bytes=cache_bytes,
                           original_disk_cache_writes=0))
        records=[]
        for cap in (1,6):
            root=folder(seed,cap)
            record=torch.load(root/"best.pt",weights_only=True,map_location="cpu")["training"]
            records.append(record)
            assert record["steps"]<=2400 and len(record["trace"])==101 and record["epochs"]==100
            assert record["best_epoch"]==int(np.argmin([v["select_raw_mse"] for v in record["trace"]]))
            total+=record["steps"]
            for dest,label in [(root,f"GROUP_CAP{cap}")]+([(root/"partition","PARTITION")] if cap==6 else []):
                p=Plugin.load(dest/"selected.pt").to(DEVICE)
                assert tensor_hash(ref.experts)==tensor_hash(p.experts)
                for name in ("union","mean","std","support","block_support","centers","nproto","cutoff"):
                    assert torch.equal(getattr(ref,name),getattr(p,name))
                assert p.meta["source_columns"]==ref.meta["source_columns"] and p.meta["source_selection"]==parent.selection["id"]
                u=p.rotated()
                torch.testing.assert_close(u@u.transpose(-1,-2),p.union@p.union.transpose(-1,-2),atol=3e-5,rtol=2e-5)
                if label=="PARTITION":
                    par=ComponentPlugin.load(root/"selected.pt")
                    for k,v in par.state_dict().items():
                        if k not in ("owner","enabled"):
                            assert torch.equal(v,p.state_dict()[k].cpu())
                x,b,*_=next(batches(data["test"][0],cfg=p.cfg))
                for aux in (False,True):
                    if DEVICE.type=="cuda":
                        gc.collect();torch.cuda.empty_cache()
                        resident=torch.cuda.memory_allocated()
                        torch.cuda.reset_peak_memory_stats()
                    z=p(x,b,return_aux=aux)
                    clock()
                    peak=torch.cuda.max_memory_allocated() if DEVICE.type=="cuda" else None
                    memory.append(dict(seed=seed,system=label,path="audit_aux" if aux else "audit_prediction",
                        resident_with_reference_models=resident if DEVICE.type=="cuda" else None,
                        peak_allocated=peak,forward_increment=peak-resident if peak is not None else None))
                    del z
                snapshot=p.prepare_inference()
                for mode,net,aux in [("strict_fast",p,False),("prepared_fast",snapshot,False),("prepared_aux",snapshot,True)]:
                    measurement=timing(lambda:net(x,b,return_aux=aux))
                    latency.append(dict(seed=seed,system=label,path=mode,batch=len(x),**measurement))
                del p,snapshot
        a,b=records
        for key in ("union_hash","initial_shared","source_columns","batch_order","shared_parameters","rotation_parameters"):
            assert a[key]==b[key],key
        pairs.append(dict(seed=seed,source_sha=parent_sha,union_hash=a["union_hash"],initial_shared=a["initial_shared"],
                          order=a["batch_order"],same_encoder_router=True,same_union=True,state_rotation_updates=[v["state_updates"] for v in records]))
    assert total==14400
    write(OUT/"pair_audit.json",dict(optimizer_steps=total,v05=oldchecks,pairs=pairs,cache_profile=cached))
    pd.DataFrame(latency).to_csv(OUT/"deployment_latency.csv",index=False)
    pd.DataFrame(memory).to_csv(OUT/"memory_profile.csv",index=False)


if __name__=="__main__":
    main()
