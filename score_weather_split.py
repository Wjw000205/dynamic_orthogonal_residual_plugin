"""After lock, score raw selected and final-epoch systems on all eligible future origins."""
import numpy as np
import pandas as pd
import torch

from native import sha,write
from oci_runtime import Model
from oci_study import DEVICE,read
from weather_roll_data import PLAN,ROOT,Timeline,H
from train_weather_split import anchor_path,folder
from weather_split_model import SplitModel
from weather_split_stats import summarize


def measure(o,b,y,g,a0,base_mse,base_mae,anchor_mse,anchor_mae):
    e=g.columns().double().mT@(y.double()-b.double())-a0.double()
    delta=o["final_coefficients"].double()-a0.double()
    unit=a0.double()/a0.double().norm(dim=1,keepdim=True).clamp_min(1e-4)
    radial=torch.where(a0.double().norm(dim=1,keepdim=True)>1e-4,unit*(unit*delta).sum(1,keepdim=True),0.)
    tangent=delta-radial
    den=b.size(1)*b.size(2)
    inner=lambda d:(e*d).sum((1,2))/den
    energy=lambda d:d.square().sum((1,2))/den
    err=o["prediction"].double()-y.double()
    cols=dict(base_mse=base_mse,base_mae=base_mae,anchor_mse=anchor_mse,anchor_mae=anchor_mae,
              mse=err.square().mean((1,2)),mae=err.abs().mean((1,2)),energy=energy(delta),inner=inner(delta),
              radial_gain=2*inner(radial)-energy(radial),tangent_gain=2*inner(tangent)-energy(tangent),
              near_fraction=(a0.double().norm(dim=1)<=1e-4).double().mean(1))
    values=torch.stack(list(cols.values()),dim=1).cpu().numpy()
    if not np.isfinite(values).all():
        raise FloatingPointError("non-finite future-window metric")
    return pd.DataFrame(values,columns=list(cols))


@torch.inference_mode()
def main():
    t=Timeline()
    lock=read(ROOT/"training_lock.json")
    assert lock["timeline"]==sha(ROOT/"timeline.json") and lock["plan"]==sha(ROOT/"protocol.json")
    assert all(sha(k)==v for k,v in lock["files"].items())
    rec=read(ROOT/"data/source_receipt.json")
    assert all(sha(ROOT/"data"/p)==v for p,v in rec["files"].items())
    test_counts={}
    frames=[]
    for fold,_,_,test_indices in t.folds():
        test_counts[fold]=len(test_indices)
        for seed in (2027,2028,2029):
            anchor=Model.load(anchor_path(seed)).to(DEVICE)
            models={}
            epochs={}
            for arm in PLAN["arms"]:
                dest=folder(fold,seed,arm)
                r=read(dest/"training.json")
                assert r["source"]["anchor"]==sha(anchor_path(seed))
                epochs[arm]=r["epoch"]
                load=Model.load if arm=="mlp_matched" else SplitModel.load
                for policy in ("selected","last"):
                    if policy=="last" and epochs[arm]==6:
                        continue
                    models[(policy,arm)]=load(dest/(policy+".pt")).to(DEVICE)
            blocks=[]
            for ix in np.array_split(test_indices,range(16,len(test_indices),16)):
                x,b,y,g=t.batch(ix)
                z=anchor.encoder(x,b)
                a0=g.columns().mT@anchor.initial(z).squeeze(-1)
                anchor_pred=b+g.columns()@a0
                baseerr=b.double()-y.double()
                aerr=anchor_pred.double()-y.double()
                refs=(baseerr.square().mean((1,2)),baseerr.abs().mean((1,2)),aerr.square().mean((1,2)),aerr.abs().mean((1,2)))
                for (policy,arm),net in models.items():
                    o=net.decode(z,b,g,"aux")
                    if policy=="selected" and epochs[arm]==0:
                        assert torch.equal(o["final_coefficients"],a0)
                    frame=measure(o,b,y,g,a0,*refs).assign(fold=fold,seed=seed,arm=arm,policy=policy,
                           origin=t.ticks[ix],timestamp=t.times[ix],selected_epoch=epochs[arm])
                    blocks.append(frame)
                    if policy=="selected" and epochs[arm]==6:
                        blocks.append(frame.assign(policy="last"))
            per=pd.concat(blocks,ignore_index=True)
            frames.append(per)
            print(fold,seed,len(test_indices),flush=True)
    df=pd.concat(frames,ignore_index=True)
    df.to_csv(ROOT/"evaluation_origins.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    for name,sub in df.groupby("policy"):
        summarize(sub,ROOT/name,horizon=H,time_col="timestamp")
    write(ROOT/"evaluation_receipt.json",dict(n_origins=sum(test_counts.values()),folds=test_counts,rows=len(df),
          training_lock=sha(ROOT/"training_lock.json"),source=sha(__file__),stats=sha("weather_split_stats.py"),
          data_sha=sha(ROOT/"evaluation_origins.csv.gz")))


if __name__=="__main__":
    main()
