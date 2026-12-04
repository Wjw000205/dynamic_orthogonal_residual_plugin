"""Post-hoc decomposition of matching gains with fixed Weather owner groups and frozen heads."""
import argparse
import numpy as np
import pandas as pd
import torch

from adaptive_data import OUT, PLAN
from adaptive_policy import POOLS
from oci_study import read
from replay_adaptive import Archive
from select_adaptive import models, verify

POOL = POOLS["owner"]
DEST = OUT/"split_audit"
EPS = 1e-12
PARTS = ("select","gate","evaluation")
KEY = ["fold","seed","state"]


@torch.inference_mode()
def measure(t, fold, seed, anchor, nets):
    """Save all observed gains/energies before diagnostic ranking. No model updates."""
    root = OUT/fold/str(seed)
    plans = read(root/"plans.json")["policies"]
    epochs = {k:read(root/(k+".json"))["epoch"] for k in POOL}
    rows = []
    for part in PARTS:
        ids = t.indices(fold,part)
        values, states = [], []
        for i in range(0,len(ids),32):
            x,b,y,g = t.batch(ids[i:i+32])
            z = anchor.encoder(x,b)
            mask = g.masks().double()
            if mask.size(1)!=2 or not (mask.sum(-1)>0).all():
                raise ValueError("Expected the two populated Weather owner groups")
            states.append(g.state)
            a = g.columns().double().mT@(y.double()-b)
            scale = b.size(1)*b.size(2)
            stats = []
            for k in POOL:
                pred = nets[k](z,g).double()
                energy = pred.square().sum(2)
                gain = ((2*a-pred)*pred).sum(2)
                stats.append(mask@torch.stack([gain,energy],-1)/scale)
            values.append(torch.stack(stats,2))
        values = torch.cat(values).cpu().numpy()
        states = torch.cat(states).cpu().numpy()
        for state in np.unique(states):
            take = states==state
            mean = values[take].mean(0)
            for slot in range(2):
                choices = {}
                for arm in ("owner_same","owner_match"):
                    plan = plans[arm+"_gate"]
                    entry = plan["states"].get(str(state))
                    choice = entry["groups"][str(slot)] if entry else dict(expert=plan["fallback"],enabled=False)
                    choices[arm] = choice["expert"]
                    choices[arm+"_on"] = choice["enabled"]
                    if part=="select":
                        np.testing.assert_allclose(mean[slot,POOL.index(choice["expert"]),0],
                                                   choice["select_gain"],atol=2e-12,rtol=0)
                for j,k in enumerate(POOL):
                    gain,energy = mean[slot,j]
                    rows.append(dict(fold=fold,seed=seed,state=int(state),slot=slot,part=part,
                                     n=int(take.sum()),expert=k,epoch=epochs[k],gain=gain,energy=energy,**choices))
    return rows


def collect():
    verify(OUT/"training_lock.json")
    verify(OUT/"policy_lock.json")
    t = Archive()
    rows = []
    for path in sorted(OUT.glob("2021-*/windows.json")):
        fold = path.parent.name
        for seed in PLAN["seeds"]:
            anchor,nets = models(path.parent/str(seed),seed,t)
            rows.extend(measure(t,fold,seed,anchor,nets))
            print(fold,seed,flush=True)
    return pd.DataFrame(rows)


def comparisons(measured):
    records = []
    for key, data in measured.groupby(KEY):
        rows = [dict(zip(KEY,key),slot=k) for k in range(2)]
        for part in PARTS:
            p = data[data.part==part]
            if p.empty:
                continue
            gain = p.pivot(index="slot",columns="expert",values="gain").loc[[0,1],list(POOL)].to_numpy()
            energy = p.pivot(index="slot",columns="expert",values="energy").loc[[0,1],list(POOL)].to_numpy()
            best_joint = gain.sum(0).argmax()
            positive = np.maximum(gain,0.)
            best_switchable = positive.sum(0).argmax()
            for k,r in enumerate(rows):
                d = p[p.slot==k].iloc[0]
                same,match = POOL.index(d.owner_same),POOL.index(d.owner_match)
                winners = np.flatnonzero(gain[k]>=gain[k].max()-EPS)
                if part=="select":
                    assert match in winners and gain.sum(0)[same]>=gain.sum(0).max()-EPS
                r.update(same=d.owner_same,match=d.owner_match,changed=same!=match,
                         same_on=d.owner_same_on,match_on=d.owner_match_on)
                stats = dict(n=d.n,same_gain=gain[k,same],match_gain=gain[k,match],
                             delta=gain[k,match]-gain[k,same],match_zero=energy[k,match]==0,
                             same_zero=energy[k,same]==0,
                             same_gated_gain=gain[k,same]*d.owner_same_on,
                             match_gated_gain=gain[k,match]*d.owner_match_on,
                             winners="|".join(POOL[i] for i in winners),unique=len(winners)==1,
                             match_best=match in winners,
                             hindsight_same=POOL[best_joint],hindsight_same_gain=gain[k,best_joint],
                             hindsight_match_gain=gain[k].max(),
                             hindsight_extra=gain[k].max()-gain[k,best_joint],
                             hindsight_same_switch=positive[k,best_switchable],
                             hindsight_match_switch=positive[k].max(),
                             hindsight_switch_extra=positive[k].max()-positive[k,best_switchable])
                r.update({part+"_"+k:v for k,v in stats.items()})
        records.extend(rows)
    return pd.DataFrame(records)


def aggregate(panel,fold,seed):
    # Each slot's gain contributes additively to the full result.
    q = panel.dropna(subset=["evaluation_n"])
    n = q.evaluation_n.sum()/2
    row = dict(fold=fold,seed=seed,n_seed_origins=int(n))
    for col in ["same_gain","match_gain","delta","same_gated_gain","match_gated_gain",
                "hindsight_same_gain","hindsight_match_gain","hindsight_extra",
                "hindsight_same_switch","hindsight_match_switch","hindsight_switch_extra"]:
        row[col] = (q["evaluation_"+col]*q.evaluation_n).sum()/n
    for k in range(2):
        v = q[q.slot==k]
        for col in ["same_gain","match_gain","delta","hindsight_extra"]:
            row[f"group{k}_"+col] = (v["evaluation_"+col]*v.evaluation_n).sum()/n
    for part in PARTS:
        v = panel.dropna(subset=[part+"_n"])
        row[part+"_natural_delta"] = 2*np.average(v[part+"_delta"],weights=v[part+"_n"])
        # Same route weights across all three periods. No missing-state imputations.
        v = panel.dropna(subset=[k+"_n" for k in PARTS])
        row[part+"_common_delta"] = 2*np.average(v[part+"_delta"],weights=v.evaluation_n)
        row["common_n_seed_origins"] = int(v.evaluation_n.sum()/2)
    return row


def summarize(m):
    p = comparisons(m)
    p["both_unique"] = p.select_unique.eq(True)&p.evaluation_unique.eq(True)
    p["retained_unique_winner"] = p.both_unique&p.evaluation_match_best.eq(True)
    p["full_delta_contribution"] = p.evaluation_delta*p.evaluation_n/(p.evaluation_n.sum()/2)
    p["change_type"] = np.select(
        [p.evaluation_n.isna(),~p.changed,p.evaluation_match_zero.eq(True),p.evaluation_same_zero.eq(True)],
        ["no_evaluation","same","match_zero","same_zero"],default="both_nonzero")
    p.to_csv(DEST/"matching_groups.csv",index=False)
    q = p.dropna(subset=["evaluation_n"])
    route_rows = []
    for (state,slot),v in q.groupby(["state","slot"]):
        row = dict(state=state,slot=slot,n_seed_origins=int(v.evaluation_n.sum()),
                   unique_both=int(v.both_unique.sum()),retained=int(v.retained_unique_winner.sum()))
        for col in ("same_gain","match_gain","delta","hindsight_extra"):
            row[col] = (v.evaluation_n*v["evaluation_"+col]).sum()/(q.evaluation_n.sum()/2)
        route_rows.append(row)
    pd.DataFrame(route_rows).to_csv(DEST/"matching_routes.csv",index=False)
    scores = pd.read_csv(OUT/"by_fold_seed.csv").set_index(["fold","seed","arm"])
    summaries = []
    for (f,s),v in p.groupby(["fold","seed"]):
        r = aggregate(v,f,s)
        for arm,col in [("owner_same","same_gain"),("owner_match","match_gain"),
                        ("owner_same_gate","same_gated_gain"),("owner_match_gate","match_gated_gain")]:
            expected = scores.loc[(f,s,arm),"base_mse_gain"]
            np.testing.assert_allclose(r[col],expected,rtol=0,atol=2e-7)
        summaries.append(r)
    for s,v in p.groupby("seed"):
        summaries.append(aggregate(v,"all",s))
    for f,v in p.groupby("fold"):
        summaries.append(aggregate(v,f,"all"))
    summaries.append(aggregate(p,"all","all"))
    summary = pd.DataFrame(summaries)
    summary.to_csv(DEST/"matching_summary.csv",index=False)
    return p,summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reuse",action="store_true",help="Regenerate summary from previously measured group gains")
    args = parser.parse_args()
    DEST.mkdir(exist_ok=True,parents=True)
    path = DEST/"matching_candidates.csv"
    if not args.reuse:
        collect().to_csv(path,index=False)
    p,summary = summarize(pd.read_csv(path,float_precision="round_trip"))
    print(summary.tail(1).T)


if __name__=="__main__":
    main()
