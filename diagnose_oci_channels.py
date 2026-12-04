"""Post-hoc fit-only role-swap diagnostic. Never feeds a synthetic target to a model."""
import numpy as np
import pandas as pd
import torch
from oci_study import DEVICE, ROOT, PRIMARY, FrozenBank, Control, OCINet, generate, ridge_features, ridge_predict


@torch.no_grad()
def main():
    rows = []
    for seed in PRIMARY:
        split,axes = generate(4,seed,"core")
        x,b = [t.to(DEVICE) for t in split["fit"][0].tensors[:2]]
        mu = torch.tensor(split["fit"][-1],device=DEVICE)
        axes = torch.tensor(axes,device=DEVICE)
        swapped = x[:,:,[0,2,1,3]]
        route = FrozenBank.load(ROOT/f"bank-{seed}.pt").to(DEVICE)
        state = (b[:,0,0]>0).long()
        frames = axes.T[(4*state[:,None])+torch.arange(4,device=DEVICE)].transpose(1,2)
        def signal(z):
            return frames @ ridge_features(z)[:,1:,None]
        torch.testing.assert_close(signal(x).squeeze(-1),mu,atol=3e-7,rtol=3e-6)
        for arm in ("full","initial","mlp","aligned_mlp","ridge"):
            model_path = ROOT/f"runs/{seed}/{arm}/selected.pt"
            if arm=="ridge":
                weights = torch.load(model_path,map_location=DEVICE,weights_only=True)["weights"]
                def predict(a,b,g):
                    return ridge_predict(weights,a,b,g)
            else:
                predict = (Control.load(model_path) if "mlp" in arm else OCINet.load(model_path)).to(DEVICE)
            required,actual = [],[]
            for ix in torch.arange(len(x),device=DEVICE).split(64):
                left,right,base = x[ix],swapped[ix],b[ix]
                g = route(left,base)
                assert torch.equal(g.state,route(right,base).state)
                u = g.columns().double()
                actual.append(u.mT@(predict(right,base,g)-predict(left,base,g)).double())
                required.append(u.mT@(frames[ix]@(ridge_features(right)[:,1:,None]-ridge_features(left)[:,1:,None])))
            a,t = torch.cat(actual),torch.cat(required)
            rows.append(dict(seed=seed,arm=arm,n_fit=len(x),rms_response_ratio=(a.norm()/t.norm()).item(),
                             relative_squared_error=((a-t).square().sum()/t.square().sum()).item(),
                             response_cosine=((a*t).sum()/(a.norm()*t.norm())).item()))
    pd.DataFrame(rows).to_csv(ROOT/"fit_role_swap.csv",index=False)


if __name__=="__main__":
    main()

