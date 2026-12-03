from pathlib import Path
import json
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from study_v02 import MODELS,SEEDS,load_data,features,DEVICE
from analysis_v02 import routing,block_diagnostic
from audit_v03 import V2,OUT,arrays
from plugin import Plugin
from native import write

def main():
    reports={}
    for model in MODELS:
        folder,meta,d=load_data(model)
        ds=d["geom"]
        b,y=arrays(ds)
        for seed in SEEDS:
            src=V2/model/str(seed)/"legacy"
            m=np.load(src/"proposals/geom.npy",mmap_mode="r")
            for name in ("legacy","history96"):
                p=Plugin.load(src/name/"plugin.pt",expected=meta).to(DEVICE)
                a=meta["splits"]["geom"]
                ctx=features(ds,p.cfg,p.indices).cpu().numpy()
                j,ood,*_=routing(p,ctx,ds.origins,a["start"],a["stop"])
                info,_=block_diagnostic(y-b,m,j,ood,ds.origins,a["start"],a["stop"],p.cfg)
                previous=json.loads((src/name/"blocks.json").read_text())
                info.update(old_later_origins=sum(v["windows"] for v in previous["later_blocks"]),old_kept=len(previous["kept_origins"]))
                reports[f"{model}/{seed}/{name}"]=info
    write(OUT/"block_diagnostics.json",reports)

if __name__=="__main__":
    torch.set_num_threads(2)
    with threadpool_limits(limits=1):main()
