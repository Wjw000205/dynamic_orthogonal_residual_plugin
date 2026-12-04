"""Numerical geometry and private single-step intervention on bound, trained copies."""
import copy
import torch
import pandas as pd

from adapt_v05 import SEEDS
from diagnose_independence import OUT,baseline,component_losses
from experiment import DEVICE,batches
from factorial_v02 import generate
from fit_independence import folder
from plugin import Plugin
from train_v06 import cache
from verify_v06 import coeff_loss


def run():
    geom,isolations=[],[]
    for seed in SEEDS:
        p,_=baseline(seed)
        ds=generate(4,seed,"core")[0]["fit"][0]
        with torch.no_grad():
            for x,b,_,ids in batches(ds,cfg=p.cfg):
                out=p(x,b)
                q=out["raw_geometry_columns"].double()
                v=out["raw_components"].double()
                m=out["candidate_predictions"].double()
                for k in range(q.shape[1]):
                    active=out["raw_component_ranks"][:,k]>0
                    if not active.any():
                        continue
                    mk,vk=m[:,k],v[:,k]
                    for l in range(k):
                        take=active&(out["raw_component_ranks"][:,l]>0)
                        if not take.any():
                            continue
                        # Frobenius inner product over H,C; validity is independent of the gate.
                        vk1,vl=vk[take],v[take,l]
                        norm=vk1.flatten(1).norm(dim=1)*vl.flatten(1).norm(dim=1)
                        dot=(vk1*vl).sum((1,2))
                        valid=norm>0
                        cross=q[take,k].mT@q[take,l]
                        geom.append(dict(seed=seed,batch_start=int(ids[0]),k=k,l=l,n=int(take.sum()),
                           zero_pairs=int((~valid).sum()),max_cross_basis=float(cross.abs().max()),
                           max_abs_inner=float(dot.abs().max()),
                           max_abs_cos=float((dot[valid]/norm[valid]).abs().max()) if valid.any() else None))
                    # Record candidate leakage separately from final correction errors.
                    perp=mk-q[:,k]@(q[:,k].mT@mk)
                    geom.append(dict(seed=seed,batch_start=int(ids[0]),k=k,l=k,n=int(active.sum()),
                                     candidate_energy_sum=float(mk[active].square().sum()),
                                     outside_candidate_energy_sum=float(perp[active].square().sum())))
        selected=Plugin.load(folder(seed,"private")/"selected.pt").to(DEVICE)
        batch=tuple(t[:64] for t in cache(selected,ds))
        slots,_,before,_=component_losses(selected,batch)
        for k in slots.tolist():
            model=copy.deepcopy(selected)
            opt=torch.optim.AdamW(model.predictor.parameters(),lr=.001,weight_decay=.0001)
            _,q,_,m,*_=model.compute(*batch[:3],slots.new_tensor([k]))
            coeff_loss(q,m,batch[4]-batch[3]).backward()
            for l in slots.tolist():
                if l!=k:
                    assert all(t.grad is None for t in model.predictor[str(l)].parameters())
            opt.step()
            with torch.no_grad():
                after=component_losses(model,batch)[2]
                change=(after-before.detach()).abs().amax((0,2,3))
                for i,l in enumerate(slots.tolist()):
                    if k!=l:
                        assert float(change[i])==0
                    else:
                        assert float(change[i])>0
                    isolations.append(dict(seed=seed,updated=k,measured=l,max_abs_change=float(change[i]),
                                            private_grad_absent=all(t.grad is None for t in model.predictor[str(l)].parameters())))
    pd.DataFrame(geom).to_csv(OUT/"geometry_detail.csv",index=False)
    pd.DataFrame(isolations).to_csv(OUT/"private_isolation.csv",index=False)


if __name__=="__main__":
    run()
