from pathlib import Path
import json
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from study_v02 import MODELS,SEEDS,load_data,features,DEVICE
from analysis_v02 import routing,block_diagnostic,accumulate,local_frame,frame_score
from audit_v03 import V2,OUT,arrays
from plugin import Plugin
from native import write

def main():
    path=OUT/"block_diagnostics.json"
    reports=json.loads(path.read_text()) if path.exists() else {}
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
                key=f"{model}/{seed}/{name}"
                if key in reports:
                    info=reports[key]
                else:
                    info,_=block_diagnostic(y-b,m,j,ood,ds.origins,a["start"],a["stop"],p.cfg)
                info.pop("complete_blocks",None)
                info["full_width_origin_groups"]=sum(n==p.cfg.block_size(96) for n in info["windows_by_block"])
                info["tail_group_windows"]=info["windows_by_block"][-1]
                sparse=[]
                for fold in info["later_blocks"]:
                    if fold["status"]=="OK" or not fold["train"]:continue
                    train=np.searchsorted(ds.origins,fold["train"]);score=np.searchsorted(ds.origins,fold["score"])
                    moments=accumulate(y-b,m,j,ood,p.cfg,train)
                    frame=local_frame(moments,p.cfg)
                    used=np.where(ood[score]|(np.array([v.n for v in moments])[j[score]]<p.cfg.min_support),0,j[score])
                    sparse.append(dict(origins=ds.origins[score].tolist(),n_train=len(train),n_score=len(score),local_rate=float((used!=0).mean()),
                        dynamic=frame_score(frame,(y-b)[score],m[score],used),parent=frame_score(frame,(y-b)[score],m[score],used*0),
                        status="DESCRIPTIVE_GLOBAL_ONLY_LOW_TRAIN_SUPPORT"))
                info["sparse_fold_sensitivity"]=sparse
                previous=json.loads((src/name/"blocks.json").read_text())
                info.update(old_later_origins=sum(v["windows"] for v in previous["later_blocks"]),old_kept=len(previous["kept_origins"]))
                reports[f"{model}/{seed}/{name}"]=info
    write(OUT/"block_diagnostics.json",reports)

if __name__=="__main__":
    torch.set_num_threads(2)
    with threadpool_limits(limits=1):main()
