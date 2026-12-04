"""Exploratory control. Vary whether expert choice can depend on target identity."""
import numpy as np
import pandas as pd
import torch

from adaptive_data import OUT,PLAN
from adaptive_policy import POOLS
from oci_study import read
from replay_adaptive import Archive
from select_adaptive import models,verify
from summarize_adaptive import paired_intervals,seed_effects

ROOT = OUT/"split_audit"
POOL = POOLS["owner"]
ARMS = ("owner_same","owner_match","channel_same","channel_match")


def choose(scores,state_count):
    # scores[s] is [expert,slot,channel]. Unseen states receive private MLP.
    _,slots,c = next(iter(scores.values())).shape
    table = np.zeros((state_count,len(ARMS),slots,c),dtype=np.int64)
    for state,v in scores.items():
        table[state,0] = v.sum((1,2)).argmax()
        table[state,1] = v.sum(2).argmax(0)[:,None]
        table[state,2] = v.sum(1).argmax(0)[None,:]
        table[state,3] = v.argmax(0)
    return table


@torch.inference_mode()
def measure(t,fold,seed):
    anchor,nets = models(OUT/fold/str(seed),seed,t)
    def batches(part):
        ids = t.indices(fold,part)
        for i in range(0,len(ids),32):
            ix = ids[i:i+32]
            x,b,y,g = t.batch(ix)
            z = anchor.encoder(x,b)
            a = torch.stack([nets[k](z,g) for k in POOL],1).double()
            yield ix,g,y.double()-b,a

    route,values = [],[]
    for _,g,e,a in batches("select"):
        u = g.columns().double()
        target = u.mT@e
        gains = ((2*target[:,None]-a)*a)/e.size(1)
        values.append((g.masks().double()[:,None]@gains).cpu().numpy())
        route.extend(g.state.tolist())
    values = np.concatenate(values)
    scores = {s:values[np.array(route)==s].mean(0) for s in set(route)}
    table = choose(scores,len(t.bank.union))
    choices = torch.as_tensor(table,device=t.bank.union.device)
    rows,totals,changes = [],[],[]
    zero = np.array([read(OUT/fold/str(seed)/(k+".json"))["epoch"]==0 for k in POOL])
    for ix,g,e,a in batches("evaluation"):
        u = g.columns().double()
        n,p,k,c = choices[g.state].shape
        idx = choices[g.state].gather(2,g.owner.clamp_min(0)[:,None,:,None].expand(n,p,-1,c))
        pred = a.gather(1,idx)
        error = e[:,None]-u[:,None]@pred
        mse = error.square().mean(2)
        mae = error.abs().mean(2)
        # Attribute the target-specific same-family improvement to actual switches.
        # Epoch zero is an exact zero field in these three full-correction banks.
        for j in np.flatnonzero(zero):
            assert torch.count_nonzero(a[:,j])==0
        src,dst = table[g.state.cpu().numpy()][:,[0,2],0,:].transpose(1,0,2)
        case = np.select([src==dst,zero[src]&zero[dst],zero[src],zero[dst]],
                         ["unchanged","both_zero","activate","disable"],default="change_nonzero")
        diff = (mse[:,0]-mse[:,2]).cpu().numpy()
        for label in np.unique(case):
            take = case==label
            changes.append(dict(fold=fold,seed=seed,case=label,n=int(take.sum()),gain_sum=diff[take].sum()))
        totals.append(torch.cat([e.square().mean(1)[:,None],mse,mae],1).sum(0))
        rows.append(pd.DataFrame(dict(fold=fold,seed=seed,origin=np.repeat(t.ticks[ix],p),
                    arm=np.tile(ARMS,n),mse=mse.mean(2).cpu().numpy().ravel(),
                    mae=mae.mean(2).cpu().numpy().ravel())))
    panel = pd.concat(rows,ignore_index=True)
    n = panel.origin.nunique()
    avg = torch.stack(totals).sum(0).cpu().numpy()/n
    channels = [dict(fold=fold,seed=seed,n=n,channel=name,base=avg[0,j],
                     **{arm:avg[i+1,j] for i,arm in enumerate(ARMS)})
                for j,name in enumerate(anchor.spec.targets)]
    assignments = [dict(fold=fold,seed=seed,state=s,select_n=route.count(s),arm=arm,
                        slot=k,channel=name,expert=POOL[table[s,i,k,j]])
                   for s in range(len(table)) for i,arm in enumerate(ARMS)
                   for k in range(table.shape[2]) for j,name in enumerate(anchor.spec.targets)]
    return panel,channels,assignments,changes


def main():
    verify(OUT/"training_lock.json")
    verify(OUT/"policy_lock.json")
    t = Archive()
    frames,channels,assignments,changes = [],[],[],[]
    for path in sorted(OUT.glob("2021-*/windows.json")):
        for seed in PLAN["seeds"]:
            f,c,a,d = measure(t,path.parent.name,seed)
            changes.extend(d)
            frames.append(f)
            channels.extend(c)
            assignments.extend(a)
            print(path.parent.name,seed,flush=True)
    df = pd.concat(frames,ignore_index=True)
    old = pd.read_csv(OUT/"origins.csv.gz")
    keys = ["fold","seed","arm","origin"]
    def owner(d):
        return d[d.arm.isin(ARMS[:2])].set_index(keys)[["mse","mae"]].sort_index()
    pd.testing.assert_frame_equal(owner(df),owner(old),rtol=2e-5,atol=2e-6)
    def agg(keys):
        return df.groupby(keys+["arm"]).agg(mse=("mse","mean"),mae=("mae","mean"),
                                           n_origins=("origin","nunique")).reset_index()
    monthly,seed = agg(["fold","seed"]),agg(["seed"])
    pairs = [(a,b,m) for a,b in [("channel_same","owner_same"),("channel_match","owner_match"),
             ("channel_match","channel_same")] for m in ("mse","mae")]
    effects = seed_effects(monthly,seed,pairs)
    ci,_ = paired_intervals(df,pairs,effects)
    switches = pd.DataFrame(changes).groupby(["fold","seed","case"],as_index=False)[["n","gain_sum"]].sum()
    switches["contribution"] = switches.gain_sum/switches.n.sum()
    mse = agg([]).set_index("arm").mse
    np.testing.assert_allclose(switches.contribution.sum(),mse.owner_same-mse.channel_same,atol=1e-10)
    switches.to_csv(ROOT/"channel_switches.csv",index=False)
    df.to_csv(ROOT/"channel_origins.csv.gz",index=False,compression=dict(method="gzip",mtime=0,compresslevel=4))
    for name,data in [("monthly",monthly),("by_seed",seed),("pairs",ci),("summary",agg([])),
                      ("targets",pd.DataFrame(channels)),("choices",pd.DataFrame(assignments))]:
        data.to_csv(ROOT/("channel_"+name+".csv"),index=False)
    print(agg([]))


if __name__=="__main__":
    main()
