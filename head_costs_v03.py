"""Profile only the saved pair of decoder heads on identical frozen features."""
import numpy as np
import pandas as pd
import torch
from audit_v03 import OUT,resource
from factorial_v02 import generate
from mechanism_v03 import CFG,COLS
from plugin import Plugin,query
from study_v02 import DEVICE,SEEDS

@torch.no_grad()
def main():
    rows=[]
    for seed in SEEDS:
        ds=generate(4,seed,"core")[0]["select"][0]
        x,b=[v[:64].to(DEVICE) for v in ds.tensors[:2]]
        files=(OUT/"synthetic"/str(seed)).glob("*_*.pt")
        for path in sorted(files):
            method,n=path.stem.rsplit("_",1)
            if method not in ("scalar","dct") or not n.isdigit():continue
            p=Plugin(16,[0],dict(columns=COLS),cfg=CFG(seed))
            p.experts.reset_heads(16,method,16,seed+3100)
            p.experts.load_state_dict(torch.load(path,map_location="cpu",weights_only=True))
            net=p.experts.to(DEVICE).eval()
            views=net.encode_views(x,[0],(0,1,2));queries=query(x,b,[0])
            def fn():return net.decode(views,queries,(0,1,2))
            stat=resource(fn,[net.heads],len(x))
            hidden=net.cfg.hidden_dim;h=16
            macs=3*(h*(hidden+4)*hidden+(h*hidden if method=="scalar" else hidden*h+h*h))
            rows.append(dict(seed=seed,decoder=method,budget=int(n),head_params=sum(v.numel() for v in net.heads.parameters()),
                        flops_per_sample=2*macs,ms_batch64=stat["ms"],resident_bytes=stat["resident_parameter_bytes"],
                        scope="decoder only on cached identical history/query, linear MAC and DCT reconstruction; pooling and elementwise ops excluded"))
            del net,p,views,queries
    pd.DataFrame(rows).to_csv(OUT/"decoder_costs.csv",index=False)

if __name__=="__main__":
    torch.set_num_threads(2)
    main()
