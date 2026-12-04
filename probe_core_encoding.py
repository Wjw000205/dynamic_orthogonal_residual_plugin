"""P_fit-only readout of the four core generator statistics from the frozen input."""
import numpy as np
import pandas as pd
from diagnose_independence import OUT,SEEDS,baseline
from factorial_v02 import generate
from train_v06 import cache


def main():
    rows=[]
    for seed in SEEDS:
        p,_=baseline(seed)
        ds=generate(4,seed,"core")[0]["fit"][0]
        x=ds.tensors[0].double().numpy()
        target=np.stack([x[:,-4:,0].mean(1),x[:,:6,0].mean(1),x[:,:,1].mean(1),x[:,:,2].mean(1)],1)
        ctx,query,*_=cache(p,ds)
        # Under core, B is constant across H; query at horizon zero contains B and last target.
        features=np.column_stack([ctx.cpu().reshape(len(ds),-1),query[:,0,0,:2].cpu(),np.ones(len(ds))]).astype("float64")
        coefficients,_,rank,_=np.linalg.lstsq(features[:1024],target[:1024],rcond=1e-8)
        estimates=features[1024:]@coefficients
        error=((estimates-target[1024:])**2).mean(0)
        denom=((target[1024:]-target[:1024].mean(0))**2).mean(0)
        for role,mse,var in zip(("recent_target","early_target","other_1_mean","other_2_mean"),error,denom):
            rows.append(dict(seed=seed,role=role,n_fit=1024,n_probe=512,rank=rank,mse=mse,
                             r2_against_fit_mean=1-mse/var))
    pd.DataFrame(rows).to_csv(OUT/"core_input_probe.csv",index=False)
    print(pd.DataFrame(rows).pivot(index="role",columns="seed",values="r2_against_fit_mean"))


if __name__=="__main__":
    main()
