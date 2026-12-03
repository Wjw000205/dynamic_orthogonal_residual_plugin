"""Frozen-core transfer probes for regressions only, no additional network training."""
import json
import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits
from mechanism_v03 import OUT,CFG,COLS,generate,predict,apply_frames
from plugin import Plugin
from study_v02 import DEVICE,features,tensor_hash
from analysis_v02 import routing,accumulate,local_frame
from native import write


def main():
    seed=2027;cfg=CFG(seed)
    data0=torch.load(OUT/"synthetic"/str(seed)/"original_identity.pt",map_location=DEVICE,weights_only=True)
    rows=[]
    for rank,case in [(0,"core"),(1,"core"),(4,"hidden"),(4,"noise_only")]:
        data,axes=generate(rank,seed,case)
        p=Plugin(16,[0],dict(columns=COLS),cfg=cfg).to(DEVICE).eval()
        p.experts.load_state_dict(data0["weights"])
        ctx={k:features(v[0],cfg,[0]) for k,v in data.items()}
        p.fit_router(ctx["fit"])
        parts={}
        for k,(ds,s,ideal,latent,mu) in data.items():
            j,bad,*_=routing(p,ctx[k].cpu().numpy(),np.arange(len(s)),0,len(s)+15)
            r=(ds.tensors[2]-ds.tensors[1]).numpy()[:,:,0]
            parts[k]=dict(j=j,bad=bad,m=predict(p.experts,ds),r=r,mu=mu,true=s)
        g=parts["geom"]
        moments=accumulate(g["r"][:,:,None],g["m"][:,:,:,None],g["j"],g["bad"],cfg)
        support=np.array([v.n for v in moments]);bank=local_frame(moments,cfg)
        def evaluate(part):
            ids=np.where(part["bad"]|(support[part["j"]]<cfg.min_support),0,part["j"])
            delta=apply_frames(bank,ids,part["m"]).sum(1)
            glob=apply_frames(bank,ids*0,part["m"]).sum(1)
            return dict(base=float((part["r"]**2).mean()),raw=float(((part["r"]-delta)**2).mean()),global_mse=float(((part["r"]-glob)**2).mean()),
                        signal_error=float(((delta-part["mu"])**2).mean()),local_execution=float((ids>0).mean()))
        sel=evaluate(parts["select"]);end=evaluate(parts["test"])
        on=sel["raw"]<sel["base"]
        rows.append(dict(stage="frozen_regression",seed=seed,rank=rank,method=case,candidate="transferred core-rank4 identity",gate=on,
                    ranks=[[q.shape[1] for q in frame] for frame in bank],mse=end["raw"],deployed_mse=end["raw"] if on else end["base"],
                    candidate_hash=tensor_hash(p.experts),support=support.tolist(),**end))
    path=OUT/"mechanism_results.json"
    previous=[r for r in json.loads(path.read_text()) if r["stage"]!="frozen_regression"]
    write(path,previous+rows);pd.DataFrame(previous+rows).to_csv(path.with_suffix(".csv"),index=False)

if __name__=="__main__":
    torch.set_num_threads(2)
    with threadpool_limits(limits=1):main()
