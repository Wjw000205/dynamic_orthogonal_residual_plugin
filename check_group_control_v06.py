"""Diagnostic interventions on copies only. Never inherit deployment permission."""
import copy
import numpy as np
import pandas as pd
import torch
from diagnose_spaces_v06 import OUT,ROOT
from component_v06 import ComponentPlugin
from factorial_v02 import generate
from native import write


@torch.no_grad()
def main():
    if not torch.cuda.is_available():
        raise RuntimeError("This archive parity diagnostic requires the original CUDA execution path.")
    torch.set_num_threads(1)
    rows=[];cpu_checks=[]
    for seed in (2027,2028,2029):
        folder=ROOT/"runs"/str(seed)/"GROUP_CAP6"
        source=ComponentPlugin.load(folder/"selected.pt")
        ds=generate(4,seed,"core")[0]["test"][0]
        x,b,y,origins=ds.tensors
        table=pd.read_csv(folder/"origin_losses.csv")
        cpu=[source(xx,bb) for xx,bb in zip(x.split(64),b.split(64))]
        mse=(torch.cat([o["prediction"] for o in cpu]).double()-y.double()).square().mean((1,2)).numpy()
        cpu_checks.append(dict(seed=seed,max_origin_error=float(np.abs(mse-table.raw_mse).max()),
                         mean_score_error=float(abs(mse.mean()-table.raw_mse.mean())),
                         differing_states=int((torch.cat([o["state_id"] for o in cpu]).numpy()!=table.state).sum())))
        device="cuda"
        source.to(device)
        for name,stream in [("trained",None),("unrotated",None)]+[("permuted_owners",i) for i in range(6020,6028)]:
            model=copy.deepcopy(source)
            model.mark_ready("posthoc_frozen_readout_"+name)
            if name=="unrotated":
                for A in model.rotations: A.zero_()
            if stream is not None:
                rng=np.random.default_rng(stream)
                for j,r in enumerate(model.ranks):
                    idx=torch.tensor(rng.permutation(r),device=device)
                    model.owner[j,:r]=source.owner[j,idx]
            model.validate()
            u=model.rotated()
            torch.testing.assert_close(u@u.transpose(-1,-2),source.union@source.union.transpose(-1,-2),atol=3e-5,rtol=2e-5)
            chunks=[model(xx.to(device),bb.to(device)) for xx,bb in zip(x.split(64),b.split(64))]
            pred=torch.cat([v["raw_prediction"].cpu() for v in chunks])
            assert np.array_equal(torch.cat([v["state_id"].cpu() for v in chunks]).numpy(),table.state)
            assert all(not v["gate_enabled"] for v in chunks)
            e=(pred.double()-y.double()).square().mean((1,2)).numpy()
            if name=="trained": np.testing.assert_allclose(e,table.raw_mse,rtol=0,atol=5e-6)
            rows.append(dict(seed=seed,condition=name,permutation_seed=stream,n=len(ds),raw_mse=e.mean(),
                             extra_mse_vs_trained=(e-table.raw_mse).mean()))
    d=pd.DataFrame(rows)
    d.to_csv(OUT/"group_controls.csv",index=False)
    write(OUT/"cpu_replay.json",cpu_checks)
    print(d.groupby(["seed","condition"]).raw_mse.agg(["mean","min","max"]))
    print(cpu_checks)


if __name__=="__main__":
    main()
