"""Paired fixed-union adaptation. No final evaluation data enter this module."""
import copy
import subprocess
from pathlib import Path
import torch

from adapt_v05 import SEEDS,read
from component_v06 import ComponentPlugin,COORDINATE_READOUT
from evaluate_v04 import digest
from evaluate_v06 import select_and_export
from experiment import DEVICE
from factorial_v02 import generate
from native import sha,write
from study_v02 import tensor_hash
from train_v06 import train,source,cache,clock,folder as legacy_folder,losses

OUT=Path("reports_coefficient_fix")
ARMS=("fixed","rotated")


def folder(seed,arm):
    return OUT/"runs"/str(seed)/arm


def main():
    for seed in SEEDS:
        parent,src_sha=source(seed)
        baseline_dir=legacy_folder(seed,6)
        hist=torch.load(baseline_dir/"best.pt",map_location="cpu",weights_only=True)["training"]
        assert sha(baseline_dir/"best.pt")==read(baseline_dir/"receipt.json")["best_sha"]
        data=generate(4,seed,"core")[0]
        data_ids={s:digest(*d[0].tensors) for s,d in data.items()}
        assert data_ids==hist["sources"]["samples"]
        torch.manual_seed(seed+6000)
        old=ComponentPlugin.from_legacy(parent,6)
        assert tensor_hash(old.predictor)==hist["initial_shared"]
        t=clock()
        packed={s:cache(old,data[s][0]) for s in ("fit","select")}
        cache_seconds=clock()-t
        assert {s:digest(*v) for s,v in packed.items()}==hist["sources"]["encoded_hashes"]
        for arm in ARMS:
            dest=folder(seed,arm)
            ident=dict(protocol_sha=sha(OUT/"protocol.md"),source_sha=src_sha,samples=data_ids,
                       old_cap6_initial=hist["initial_shared"],cached_seconds=cache_seconds,
                       source_selection=parent.selection["id"],version=COORDINATE_READOUT,
                       code=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip())
            if not (dest/"best.pt").exists():
                torch.manual_seed(seed+6000)
                p=ComponentPlugin.from_legacy(parent,6,version=COORDINATE_READOUT)
                for name,v in old.state_dict().items(): assert torch.equal(v,p.state_dict()[name]),name
                p.mark_ready(p.discovery)
                train(p,packed["fit"],packed["select"],seed,6,ident,train_rotations=arm=="rotated",destination=dest)
            best=torch.load(dest/"best.pt",map_location="cpu",weights_only=True)
            rec=best["training"]
            assert sha(dest/"best.pt")==read(dest/"receipt.json")["best_sha"]
            assert rec["sources"]["source_sha"]==src_sha and rec["sources"]["protocol_sha"]==ident["protocol_sha"]
            assert rec["batch_order"]==hist["batch_order"] and rec["shared_parameters"]==hist["shared_parameters"]
            assert rec["steps"]==hist["steps"]==2400 and rec["train_rotations"]==(arm=="rotated")
            assert rec["best_epoch"]==min(rec["trace"],key=lambda v:v["select_raw_mse"])["epoch"]
            p=ComponentPlugin.restore(best["model"]).to(DEVICE)
            if arm=="fixed":
                assert not any(a.any() for a in p.rotations) and not any(rec["state_updates"])
            if (dest/"selected.pt").exists():
                bound=ComponentPlugin.load(dest/"selected.pt")
                assert bound.selection["dependencies"]==p.dependency_id()
            else:
                assert abs(losses(p,packed["select"])[:,1].mean()-rec["best_select"])<5e-6
                bound,_=select_and_export(p,packed["select"],data["select"][0],dest/"selected.pt")
                write(dest/"selection.json",dict(selection=bound.selection,best_epoch=rec["best_epoch"],
                    selected_sha=sha(dest/"selected.pt"),best_sha=sha(dest/"best.pt")))
            print(seed,arm,"selected",rec["best_epoch"],flush=True)


if __name__=="__main__":
    main()
