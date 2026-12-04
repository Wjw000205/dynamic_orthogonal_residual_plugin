"""Decompose two fixed TCN forecasts in the same level/zero-mean frame after scoring."""
import numpy as np
import pandas as pd
import torch

from adaptive_policy import group_geometry
from audit_split_partitions import ROOT,OUT,PLAN,build,partition,geometry,folds
from oci_runtime import Model
from oci_study import DEVICE,read
from replay_adaptive import Archive
from train_adaptive import load_head
from train_weather_split import anchor_path
from native import sha


@torch.inference_mode()
def main():
    t = Archive()
    table = partition(t.bank,"level")
    lock = read(ROOT/"partition_lock.json")
    rows = []
    for fold in folds():
        ids = t.indices(fold,"evaluation")
        for seed in PLAN["seeds"]:
            anchor = Model.load(anchor_path(seed)).to(DEVICE)
            union = load_head(OUT/fold/str(seed)/"union_tcn.pt",DEVICE)
            path = ROOT/"partitions"/fold/str(seed)/"level_tcn.pt"
            assert sha(path)==lock[path.as_posix()]
            split = build("level_tcn",seed).eval()
            split.load_state_dict(torch.load(path,map_location=DEVICE,weights_only=True)["pair"])
            batches = []
            for i in range(0,len(ids),32):
                x,b,y,g = t.batch(ids[i:i+32])
                z = anchor.encoder(x,b)
                geo = geometry(table,g.state)
                q = geo.columns().double()
                target = q.mT@(y.double()-b)
                a = split(z,geo).double()
                raw = g.columns().double()@union(z,group_geometry(g,"union")).double()
                other = q.mT@raw
                torch.testing.assert_close(q@other,raw,atol=2e-6,rtol=2e-6)
                def by_group(v):
                    return (geo.masks().double()@v.sum(-1).unsqueeze(-1)).squeeze(-1)/(b.size(1)*b.size(2))
                values = [by_group(target.square())]
                for pred in (other,a):
                    values.extend([by_group(pred.square()),by_group((2*target-pred)*pred)])
                batches.append(torch.stack(values,-1).cpu().numpy())
            values = np.concatenate(batches)
            for j,group in enumerate(("shape","level")):
                row = dict(fold=fold,seed=seed,group=group,n=len(ids))
                row.update(zip(["target_energy","union_energy","union_gain","split_energy","split_gain"],
                               values[:,j].mean(0)))
                rows.append(row)
    df = pd.DataFrame(rows)
    scores = pd.read_csv(ROOT/"partition_monthly.csv").pivot(index=["fold","seed"],columns="arm",values="mse")
    for label,arm in (("union","union_tcn"),("split","level_tcn")):
        actual = df.groupby(["fold","seed"])[label+"_gain"].sum()
        np.testing.assert_allclose(actual,scores.base-scores[arm],atol=2e-6,rtol=0)
    df.to_csv(ROOT/"level_contributions.csv",index=False)
    for group,v in df.groupby("group"):
        print(group,np.average(v.iloc[:,4:],weights=v.n,axis=0))


if __name__=="__main__":
    main()
