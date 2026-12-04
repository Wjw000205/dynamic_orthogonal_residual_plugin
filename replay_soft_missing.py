"""Retrospective replay of two previously observed months with naturally missing calibration."""
import gzip
import json

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

import gain_heads
from gain_data import Timeline, ROOT as OLD
from gain_runtime import bundle_from, read_plans
from native import sha, write
from oci_study import DEVICE, read
from select_soft import evidence
from soft_data import ROOT, PLAN
from soft_policy import plans, history
from soft_runtime import Maps
from summarize_adaptive import paired_intervals, seed_effects
from train_gain import verify

DEST = ROOT/"historical_missing"
MONTHS = [f"2022-{i:02d}" for i in range(3,8)]
ARMS = ("dynamic","fixed","fixed_no_gate","no_gate","soft","soft_local","scale_only",
        "scale_prior","soft_fixed","binary_match","same_match_binary","soft_ridge","soft_low")
REFERENCE = ["base","dynamic","fixed","fixed_no_gate","no_gate"]


def model(fold,seed):
    source = OLD/fold/str(seed)
    return gain_heads.load(bundle_from(source,read(source/"fit.json")),DEVICE)


def calibrate(t):
    verify(OLD/"training_lock.json")
    verify(OLD/"policy_lock.json")
    files = {f:sha(f) for f in ("select_soft.py","soft_policy.py","soft_runtime.py","replay_soft_missing.py")}
    for p in (OLD/"training_lock.json",OLD/"policy_lock.json",ROOT/"protocol.json"):
        files[p.as_posix()] = sha(p)
    info = []
    for seed in PLAN["seeds"]:
        prior = []
        for fold in MONTHS:
            w = t.windows(fold)
            current = evidence(t,w,model(fold,seed))
            with np.load(OLD/fold/str(seed)/"calibration.npz") as ref:
                for k in ("low","high"):
                    np.testing.assert_allclose(current[k],ref[k],atol=1e-10,rtol=1e-9)
            path = DEST/f"{fold}_{seed}.npz"
            np.savez_compressed(path,**current)
            files[path.as_posix()] = sha(path)
            if fold in MONTHS[-2:]:
                path = DEST/f"{fold}_{seed}.json.gz"
                policy = plans(current,prior,stress=False)
                selected = {arm:policy[arm] for arm in ARMS}
                historical = read_plans(OLD/fold/str(seed))["plans"]
                # Same ownership, coordinates, choices and execution as the archived hard policies.
                for arm in REFERENCE[1:]:
                    for a,b in zip(selected[arm],historical[arm]):
                        np.testing.assert_allclose(a["q"],b["q"],atol=1e-10,rtol=0)
                        identity = lambda p: [(g["cols"],g["action"],g["enabled"]) for g in p["groups"]]
                        assert identity(a)==identity(b)
                path.write_bytes(gzip.compress(json.dumps(selected,separators=(",",":"),allow_nan=False).encode(),mtime=0))
                files[path.as_posix()] = sha(path)
                info.append(dict(fold=fold,seed=seed,prior_weight=history(prior)[1],
                                 **{f"n{j}":len(w[f"p{j}"]) for j in range(4)},
                                 **{f"blocks{j}":int(current["support"][j]) for j in range(4)}))
            prior = [current,*prior[:2]]
            print(fold,seed,"historical evidence",flush=True)
    path = DEST/"support.csv"
    pd.DataFrame(info).to_csv(path,index=False)
    files[path.as_posix()] = sha(path)
    write(DEST/"selection_lock.json",dict(files=files))


@torch.inference_mode()
def score(t,fold,seed):
    policy = json.loads(gzip.decompress((DEST/f"{fold}_{seed}.json.gz").read_bytes()))
    maps = Maps(policy,DEVICE)
    net = model(fold,seed)
    ids = t.windows(fold)["evaluation"]
    labels = ["base",*maps.names]
    rows,groups = [],[]
    for arm,targets in policy.items():
        for c,target in enumerate(targets):
            for k,g in enumerate(target["groups"]):
                groups.append(dict(fold=fold,seed=seed,arm=arm,channel=t.channels[c],slot=k,
                                   rank=len(g["cols"]),band=g["band"],action=gain_heads.NAMES[g["action"]],
                                   alpha=g["alpha"],n=len(ids)))
    no_rain = [i for i,c in enumerate(t.channels) if c!="rain (mm)"]
    for i in range(0,len(ids),48):
        ix = ids[i:i+48]
        x,b,y = t.batch(ix)[:3]
        a = maps.coefficients(net(x,b))
        residual = (y.double()-b).mT[:,None]
        corrected = residual-maps.synthesize(a)
        e = torch.cat([residual,corrected],1)
        err = e[:,:,no_rain]
        metrics = torch.stack([e.square().mean((2,3)),e.abs().mean((2,3)),
                               err.square().mean((2,3)),err.abs().mean((2,3))],-1).cpu().numpy()
        rows.append(pd.DataFrame(dict(fold=fold,seed=seed,origin=np.repeat(t.ticks[ix],len(labels)),
                                      arm=np.tile(labels,len(ix)),**dict(zip(["mse","mae","no_rain_mse","no_rain_mae"],
                                                                        metrics.reshape(-1,4).T)))))
    return pd.concat(rows,ignore_index=True),groups


def summarize(panel,groups):
    old = OLD/"origins.csv.gz"
    assert sha(old)==read(OLD/"evaluation.json")["files"][old.as_posix()]
    prior = pd.concat([d[d.fold.isin(MONTHS[-2:])&d.arm.isin(REFERENCE)]
                       for d in pd.read_csv(old,chunksize=150000)],ignore_index=True)
    keys = ["fold","seed","origin","arm"]
    metrics = ["mse","mae","no_rain_mse","no_rain_mae"]
    actual = panel[panel.arm.isin(REFERENCE)].set_index(keys)[metrics].sort_index()
    expected = prior.set_index(keys)[metrics].sort_index()
    assert expected.index.equals(actual.index)
    delta = float(np.max(np.abs(actual.values-expected.values)))
    if not np.isfinite(delta) or delta>1e-8:
        raise ArithmeticError(f"Archived risk mismatch {delta}")
    def agg(keys):
        g = panel.groupby(keys+["arm"])
        scores = g[metrics].mean().join(g.origin.nunique().rename("n_origins"))
        # Average alpha over actual nonempty groups, then weight months by origin count.
        d = groups.assign(alpha_n=groups.alpha*groups.n,partial_n=groups.alpha.between(0,1,inclusive="neither")*groups.n,
                          positive_n=(groups.alpha>0)*groups.n,rank_n=groups["rank"]*groups.n,
                          alpha_rank_n=groups.alpha*groups["rank"]*groups.n)
        sums = d.groupby(keys+["arm"])[["n","alpha_n","partial_n","positive_n","rank_n","alpha_rank_n"]].sum()
        scores["mean_alpha"] = sums.alpha_n/sums.n
        scores["rank_weighted_alpha"] = sums.alpha_rank_n/sums.rank_n
        scores["partial_fraction"] = sums.partial_n/sums.n
        scores["positive_fraction"] = sums.positive_n/sums.n
        return scores.reset_index()
    month,seed,total = agg(["fold","seed"]),agg(["seed"]),agg([])
    contrasts = [("soft",ref,k) for ref in ("base","fixed_no_gate","no_gate","soft_local","scale_only",
                                               "scale_prior","soft_fixed","binary_match","same_match_binary")
                 for k in ("mse","mae")]
    paired,runs = paired_intervals(panel,contrasts,seed_effects(month,seed,contrasts))
    for name,df in [("by_fold_seed",month),("by_seed",seed),("by_fold",agg(["fold"])),("summary",total),
                    ("paired",paired.drop(columns="primary")),("runs",runs),("groups",groups)]:
        df.to_csv(DEST/(name+".csv"),index=False)
    panel.to_csv(DEST/"origins.csv.gz",index=False,compression=dict(method="gzip",mtime=0))
    write(DEST/"evaluation.json",dict(selection_lock=sha(DEST/"selection_lock.json"),parent_panel=sha(old),
                                    verified_rows=len(actual),max_abs_old_error=delta,
                                    files={p.name:sha(p) for p in DEST.glob("*.csv*")}))
    print(total.to_string(index=False))


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--score-only",action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    DEST.mkdir(parents=True,exist_ok=True)
    t = Timeline()
    with threadpool_limits(limits=1,user_api="blas"):
        if not args.score_only:
            calibrate(t)
        verify(DEST/"selection_lock.json")
        panels,groups = [],[]
        for fold in MONTHS[-2:]:
            for seed in PLAN["seeds"]:
                frame,rows = score(t,fold,seed)
                panels.append(frame)
                groups.extend(rows)
        summarize(pd.concat(panels,ignore_index=True),pd.DataFrame(groups))


if __name__=="__main__":
    main()
