"""P_fit-only direct MLP sensitivity. Strong P_fit+G_geom MLP remains the primary control."""
import argparse
import csv
import json
import time
from pathlib import Path
import numpy as np
import torch
from experiment import DEVICE,batches,fit,synchronize,Direct,Plugin,Windows,write,count


@torch.no_grad()
def score(model,ds,indices):
    mse,mae=0.,0.
    for x,b,y,_ in batches(ds):
        residual=(b+model(x,b,indices)[:,0]-y).double()
        mse+=residual.square().mean().item()*len(x)
        mae+=residual.abs().mean().item()*len(x)
    return mse/len(ds),mae/len(ds)


def run(path):
    folder=path.parent.parent
    rows=json.loads(path.read_text())
    complete=any(r["plugin_variant"]=="direct_residual_fit_only" for r in rows)
    if complete and path.with_name("geom_candidates.npy").exists():
        return
    seed=rows[0]["plugin_seed"]
    ds={key:Windows(folder/"cache",key) for key in ("fit","geom","select","test")}
    p=Plugin.load(path.with_name("plugin.pt")).to(DEVICE)
    # Export the exact staged candidates in audit order, as float32 blocks.
    candidates=np.lib.format.open_memmap(path.with_name("geom_candidates.npy"),mode="w+",dtype="float32",
                    shape=(len(ds["geom"]),3,p.h,len(p.indices)))
    with torch.no_grad():
        pos=0
        for x,b,_,o in batches(ds["geom"]):
            assert np.array_equal(o.numpy(),ds["geom"].origins[pos:pos+len(x)])
            candidates[pos:pos+len(x)]=p.experts(x,b,p.indices).cpu().numpy()
            pos+=len(x)
    candidates.flush()
    if complete:
        return
    # Match strong-control initialization, which follows Plugin construction.
    torch.manual_seed(seed)
    Plugin(p.h,p.indices,seed=seed)
    net=Direct().to(DEVICE)
    start=time.perf_counter()
    trace=fit(net,ds["fit"],ds["select"],p.indices,seed)
    synchronize()
    duration=time.perf_counter()-start
    smse,_=score(net,ds["select"],p.indices)
    enable=bool(smse<next(r["selection_mse"] for r in rows if r["plugin_variant"]=="base_only"))
    mse,mae=score(net,ds["test"],p.indices)
    for mode in ("raw","gated"):
        ref=next(r for r in rows if r["plugin_variant"]=="direct_residual" and r["raw_or_gated"]==mode)
        m,a=(mse,mae) if mode=="raw" or enable else (ref["base_mse"],ref["base_mae"])
        rows.append(dict(ref,plugin_variant="direct_residual_fit_only",selection_enabled=enable,
                  selection_mse=smse,plugin_mse=m,plugin_mae=a,delta_mse_pct=100*(1-m/ref["base_mse"]),train_seconds=duration))
    torch.save(dict(network=net.state_dict(),seed=seed,gate=enable,selection_trace=trace),path.with_name("direct_fit_only.pt"))
    write(path,rows)
    with path.with_suffix(".csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("folders",nargs="+",type=Path)
    torch.set_num_threads(2)
    for folder in parser.parse_args().folders:
        for path in sorted(folder.glob("seed_*/results.json")):
            run(path)
