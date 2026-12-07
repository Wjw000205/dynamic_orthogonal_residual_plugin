"""Where did the deployed ETTh1 correction point relative to the observed residual?"""
import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from audit_blend_geometry import OUT
from blend_data import Data,TASKS,SEEDS
from blend_policy import replay
from gain_runtime import read_plans
from k_policy import layout
from native import sha,write
from orthogonal_bands import cosine_basis
from select_k import observations,gather
from train_gain import verify


def run(task):
    data=Data(task)
    verify(data.root/"evaluation.json")
    u=cosine_basis(96).numpy()
    rows=[]
    for f in data.folds:
        ticks=np.array(data.blocks[f]["evaluation"],dtype=np.int64)
        for seed in SEEDS:
            folder=data.root/f/str(seed)
            plans=read_plans(folder)["plans"]["blend"]
            groups,owner=layout(plans)
            p,e=observations(data,folder,ticks)
            y=e@u
            raw=gather(p,plans)
            w,_,c,v=replay(plans,ticks,raw,y)
            pred=raw*w[:,owner]
            start=np.r_[0,1+np.flatnonzero(np.diff(owner.ravel()))]
            def sum_cols(a):
                return np.add.reduceat(a.reshape(-1),start)
            # Period means are in the orthogonal coefficient frame. All energy
            # terms use the full 96-step denominator, regardless of interval rank.
            dc=sum_cols(y.mean(0)*pred.mean(0))/96
            vp=sum_cols(pred.mean(0)**2)/96
            vy=sum_cols((y*y).mean(0))/96
            product=(w*c).mean(0)/96
            power=(w*w*v).mean(0)/96
            i=0
            for channel,t in zip(data.channels,plans):
                for slot,g in enumerate(t["groups"]):
                    gain=2*product[i]-power[i]
                    keep=float(np.clip(product[i]/power[i],0.,1.)) if power[i]>0 else 0.
                    val=g["block_gain"][0][g["action"]]
                    rows.append(dict(task=task,fold=f,seed=seed,channel=channel,slot=slot,
                        first=g["cols"][0],last=g["cols"][-1],rank=len(g["cols"]),action=g["action"],
                        current_forward_gain=val,calibration_support=g["block_weight"][0],
                        mean_alpha=w[:,i].mean(),target_mean_first=y[:,data.channels.index(channel),g["cols"][0]].mean(),
                        pred_mean_first=pred[:,data.channels.index(channel),g["cols"][0]].mean(),
                        inner=product[i],power=power[i],target_energy=vy[i],gain=gain,mean_gain=2*dc[i]-vp[i],
                        alignment=product[i]/np.sqrt(power[i]*vy[i]) if power[i]*vy[i]>0 else np.nan,
                        best_retained_fraction=keep,shrunken_gain=keep*(2*product[i]-keep*power[i]),
                        harm=max(-gain,0.),nonpositive_inner_harm=max(-gain,0.) if product[i]<=0 else 0.,
                        positive_inner_harm=max(-gain,0.) if product[i]>0 else 0.,
                        positive_validation_harm=max(-gain,0.) if val>0 else 0.))
                    i+=1
    result=pd.DataFrame(rows)
    key=["fold","seed","channel","slot"]
    archived=pd.concat([pd.read_csv(data.root/f/"groups.csv.gz").query("arm=='blend'") for f in data.folds])
    np.testing.assert_allclose(result.set_index(key).sort_index().gain,archived.set_index(key).sort_index().gain,
                               rtol=1e-10,atol=1e-11)
    return result


def main():
    tasks=[t for t in TASKS if t.startswith("ETTh1")]
    detail=pd.concat([run(t) for t in tasks],ignore_index=True)
    cols=["gain","mean_gain","harm","nonpositive_inner_harm","positive_inner_harm","positive_validation_harm","shrunken_gain"]
    # Equal-length ETTh1 blocks and identical channel counts.
    summary=detail.groupby(["task","fold"])[cols].sum()/(7*len(SEEDS))
    summary["centered_gain"]=summary.gain-summary.mean_gain
    for k in ["nonpositive_inner","positive_inner","positive_validation"]:
        summary[k+"_share"]=summary[k+"_harm"]/summary.harm
    paths=[OUT/"alignment_groups.csv.gz",OUT/"alignment_by_fold.csv"]
    detail.to_csv(paths[0],index=False,compression=dict(method="gzip",mtime=0))
    summary.to_csv(paths[1])
    write(OUT/"alignment_lock.json",dict(source=sha(__file__),files={p.as_posix():sha(p) for p in paths}))


if __name__=="__main__":
    torch.set_num_threads(1)
    with threadpool_limits(limits=1,user_api="blas"):
        main()
