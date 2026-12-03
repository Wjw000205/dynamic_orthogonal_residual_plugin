"""Re-select unchanged non-orthogonal controls from S_select; recheck every observed development origin."""
import json
from pathlib import Path
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from development_v03 import build_control,control_score,CONTROLS,OUT
from study_v02 import load_data,MODELS
from native import write

def main():
    audit=[]
    for model in MODELS:
        _,meta,ds=load_data(model)
        for path in sorted((OUT/"real"/model).glob("*/*/controls.json")):
            d=path.parent
            run=json.loads((d/"run.json").read_text())
            stored=json.loads(path.read_text());losses=np.load(d/"paired_losses.npz")
            table=json.loads((d/"results.json").read_text())
            for method in CONTROLS:
                old=stored[method]
                spec={k:v for k,v in old.items() if k not in ("id","binding","evidence_hash")}
                spec["enabled"]=False
                ctrl=build_control(method,d,meta,Path(run["direct"]),spec)
                select=control_score(ctrl,ds["select"])
                record=ctrl.select(select,ds["select"].origins)
                assert record["enabled"]==old["enabled"]
                actual=control_score(ctrl,ds["test"])
                err=float(abs(actual-losses[method]).max())
                assert err<5e-6
                for r in table:
                    if r["method"]==method:r["gate_id"]=record["id"]
                stored[method]=record
                audit.append(dict(model=model,seed=run["seed"],family=run["family"],method=method,n=len(actual),
                                  max_per_origin_loss_error=err,gate_id=record["id"]))
            write(path,stored);write(d/"results.json",table)
    write(OUT/"control_bindings.json",audit)

if __name__=="__main__":
    torch.set_num_threads(2)
    with threadpool_limits(limits=1):main()
