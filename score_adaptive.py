"""Evaluate locked forecasts, preserving paired origins and counterfactual group gains."""
import numpy as np
import pandas as pd
import torch

from adaptive_data import Extension, OUT, PLAN
from adaptive_policy import FIXED, GROUPING, apply_policy, policy_geometry
from native import sha, write
from oci_net import Geometry
from oci_study import DEVICE, read
from select_adaptive import models, verify
from train_adaptive import EXTRA, coefficients


def compile_plans(bank,plans):
    # Use the runtime gather itself to build a [state,policy,column] source lookup.
    g = Geometry(bank.union.cpu(),bank.owner.cpu(),bank.slots,torch.arange(len(bank.union))).validate()
    tags = {k:torch.full((*g.owner.shape,1),i+1,dtype=torch.long) for i,k in enumerate(FIXED)}
    rank = (g.owner>=0).sum(1)
    indices = [torch.zeros_like(g.owner),(g.owner>=0).long()*(len(FIXED)+1)]
    stats = [np.zeros((len(rank),3),int)]
    stats.append(np.array([[int(r>0),int(r>0),0] for r in rank]))
    decisions,groups = [],[]
    for arm,p in plans.items():
        index = apply_policy(p,g,tags).squeeze(-1)
        indices.append(index)
        owners = policy_geometry(p,g).owner
        values = []
        for s,row in enumerate(owners):
            entry = p["states"].get(str(s))
            family = entry["grouping"] if entry else GROUPING[p["fallback"]]
            experts,active = [],[]
            for k in row.unique().tolist():
                if k<0:
                    continue
                choice = entry["groups"][str(k)] if entry else dict(expert=p["fallback"],enabled=not p["gated"])
                expert = choice["expert"]
                on = choice["enabled"]
                cols = torch.where(row==k)[0].tolist()
                assert (index[s,cols]==(FIXED.index(expert)+1 if on else 0)).all()
                experts.append(expert)
                active.append(on)
                if arm=="adaptive_match_gate":
                    groups.append(dict(state=s,slot=k,cols=cols,expert=expert,enabled=on,
                                       select_gain=choice.get("select_gain"),
                                       calibration_gain=choice.get("gate",{}).get("pooled_gain")))
            mixed = len(set(experts))>1
            values.append([len(experts),sum(active),int(mixed)])
            decisions.append(dict(arm=arm,state=s,R=int(rank[s]),K=len(experts),active_K=sum(active),
                                  mixed=mixed,partition=family,experts="|".join(experts),
                                  enabled="|".join(str(int(a)) for a in active),
                                  select_n=entry["select_n"] if entry else 0))
        stats.append(np.asarray(values))
    return torch.stack(indices,1).to(DEVICE),np.stack(stats,1),decisions,groups


@torch.inference_mode()
def evaluate(t,fold,seed,ids):
    root = OUT/fold/str(seed)
    plans = read(root/"plans.json")["policies"]
    names = ["base",EXTRA,*plans]
    lookup,stats,decisions,groups = compile_plans(t.bank,plans)
    anchor,nets = models(root,seed,t)
    frames,raw_gains,states = [],[],[]
    max_error = 0.
    for i in range(0,len(ids),32):
        ix = ids[i:i+32]
        x,b,y,g = t.batch(ix)
        z = anchor.encoder(x,b)
        outputs = [coefficients(nets[k],k,z,b,g) for k in (*FIXED,EXTRA)]
        stack = torch.stack([torch.zeros_like(outputs[0]),*outputs],1)
        a = stack[torch.arange(len(ix),device=DEVICE)[:,None,None],lookup[g.state],
                  torch.arange(g.owner.size(1),device=DEVICE)].double()
        u = g.columns().double()
        residual = y.double()-b
        error = residual[:,None]-u[:,None]@a
        mse = error.square().mean((-2,-1))
        mae = error.abs().mean((-2,-1))
        gains = ((2*(u.mT@residual)[:,None]-a)*a).sum(-1)/(b.size(1)*b.size(2))
        discrepancy = (mse[:,:1]-mse-gains.sum(-1)).abs().max().item()
        if not torch.isfinite(error).all() or discrepancy>2e-5:
            raise ArithmeticError(f"Risk check failed {discrepancy}")
        max_error = max(max_error,discrepancy)
        state = g.state.cpu().numpy()
        states.append(state)
        raw_gains.append(gains[:,names.index("adaptive_match")].cpu().numpy())
        k,on,mixed = stats[state].reshape(-1,3).T
        frames.append(pd.DataFrame(dict(fold=fold,seed=seed,origin=np.repeat(t.ticks[ix],len(names)),
                      arm=np.tile(names,len(ix)),state=np.repeat(state,len(names)),K=k,active_K=on,
                      mixed=mixed.astype(bool),mse=mse.cpu().numpy().ravel(),mae=mae.cpu().numpy().ravel())))
    state = np.concatenate(states)
    gains = np.concatenate(raw_gains)
    for row in decisions+groups:
        take = state==row["state"]
        row.update(fold=fold,seed=seed,n=int(take.sum()))
        if "cols" in row:
            v = gains[take][:,row["cols"]].sum(1)
            row.update(raw_future_gain=float(v.mean()) if len(v) else None,
                       executed_gain=float(v.mean()) if len(v) and row["enabled"] else 0.)
    return pd.concat(frames),decisions,groups,max_error


def main():
    verify(OUT/"training_lock.json")
    verify(OUT/"policy_lock.json")
    t = Extension()
    frames,rows,groups,errors = [],[],[],[]
    for fold,_,_,_,_,ids in t.folds():
        for seed in PLAN["seeds"]:
            frame,dec,gs,err = evaluate(t,fold,seed,ids)
            frames.append(frame)
            rows.extend(dec)
            groups.extend(gs)
            errors.append(err)
            print(fold,seed,"evaluated",flush=True)
    pd.concat(frames).to_csv(OUT/"origins.csv.gz",index=False,compression=dict(method="gzip",mtime=0,compresslevel=5))
    pd.DataFrame(rows).to_csv(OUT/"state_decisions.csv",index=False)
    pd.DataFrame(groups).to_csv(OUT/"group_gains.csv",index=False)
    write(OUT/"evaluation.json",dict(policy_lock=sha(OUT/"policy_lock.json"),code=sha("score_adaptive.py"),
          max_gain_identity_error=max(errors),files={p:sha(OUT/p) for p in
          ("origins.csv.gz","state_decisions.csv","group_gains.csv")}))


if __name__=="__main__":
    main()
