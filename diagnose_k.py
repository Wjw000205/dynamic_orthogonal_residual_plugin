"""Post-score audit. Never used to choose intervals, updates, weights or seeds."""
from pathlib import Path

import numpy as np
import pandas as pd

from k_data import ROOT,TASKS,SEEDS
from native import sha,write
from oci_study import read
from train_gain import verify

KEY=["fold","seed","channel","slot"]


def stability(groups):
    """Consecutive partition change, including a check independent of K."""
    rows=[]
    for (arm,seed,ch),g in groups.groupby(["arm","seed","channel"]):
        last=None
        for f,part in g.groupby("fold",sort=True):
            cuts=set(part.end)-{96}
            if last is not None:
                rows.append(dict(arm=arm,seed=seed,channel=ch,fold=f,changed=cuts!=last,
                                 K_changed=len(cuts)!=len(last),
                                 jaccard=len(cuts&last)/len(cuts|last) if cuts|last else 1.))
            last=cuts
    return pd.DataFrame(rows)


def analyze(task):
    root=ROOT/task
    verify(root/"evaluation.json")
    folds=read(root/"policy_lock.json")["folds"]
    g,b,p=[pd.concat([pd.read_csv(root/f/(name+".csv.gz")) for f in folds],ignore_index=True)
           for name in ("groups","bands","origins")]
    n=p.origin.nunique()
    c=g.channel.nunique()
    if g.duplicated(KEY+["arm"]).any():
        raise ValueError("Duplicate group")
    x,y,z=[g[g.arm==a].set_index(KEY).sort_index() for a in ("adaptive","always","static")]
    for other in (y,z):
        pd.testing.assert_frame_equal(x[["start","end","expert","prior"]],other[["start","end","expert","prior"]])
    np.testing.assert_allclose(x.gain,np.where(x.online,y.gain,z.gain),atol=1e-12)
    np.testing.assert_allclose(x.static_gain,z.gain,atol=1e-12)
    gates=x.copy()
    gates["online_advantage"]=y.gain-z.gain
    gates["hindsight_online"]=gates.online_advantage>1e-12
    gates["mistaken_enable"]=(-gates.online_advantage).clip(lower=0).where(gates.online,0.)
    gates["missed_enable"]=gates.online_advantage.clip(lower=0).where(~gates.online,0.)
    gates["correct_enable"]=gates.online_advantage.clip(lower=0).where(gates.online,0.)
    gates["avoided_harm"]=(-gates.online_advantage).clip(lower=0).where(~gates.online,0.)
    gates["online_gain"]=y.gain
    gates["best_gate_gain"]=np.maximum(y.gain,z.gain)
    gates=gates.reset_index()
    gate_cols=["gain","static_gain","online_gain","best_gate_gain","mistaken_enable","missed_enable",
               "correct_enable","avoided_harm"]
    gates[gate_cols]=gates[gate_cols].mul(gates.n/(n*c*len(SEEDS)),axis=0)
    total=gates[gate_cols].sum()
    np.testing.assert_allclose(total.gain-total.static_gain,total.correct_enable-total.mistaken_enable,atol=1e-11)
    np.testing.assert_allclose(total.gain-total.online_gain,total.avoided_harm-total.missed_enable,atol=1e-11)
    out=dict(gate=pd.DataFrame([total]),gate_fold=gates.groupby("fold",as_index=False)[gate_cols].sum())
    g["assigned"]=g.expert!="off"
    g["executed"]=g.active_fraction>0
    g["high_rank"]=(g.end-np.maximum(g.start,32)).clip(lower=0)
    g["used_high"]=g.high_rank*g.executed
    g["neural"]=g.expert.isin(["mlp","tcn"])
    g["cross8"]=(g.start<8)&(g.end>8)
    groups=g.groupby(["arm","fold","seed","channel"]).agg(K=("K","first"),rank=("rank","sum"),
        active=("executed","sum"),assigned=("assigned","sum"),online=("online","sum"),neural=("neural","sum"),
        used_high=("used_high","sum"),cross8=("cross8","sum")).reset_index()
    if (groups["rank"]!=96).any():
        raise ValueError("Lost columns")
    out["partitions"]=groups
    out["geometry"]=groups.groupby("arm",as_index=False).agg(mean_K=("K","mean"),median_K=("K","median"),
        min_K=("K","min"),max_K=("K","max"),active=("active","mean"),assigned=("assigned","mean"),
        online=("online","mean"),neural=("neural","mean"),used_high=("used_high","mean"),cross8=("cross8","mean"))
    out["ranks"]=g.groupby(["arm","rank"]).size().rename("groups").reset_index()
    out["persistence"]=stability(g).groupby("arm",as_index=False)[["changed","K_changed","jaccard"]].mean()
    cols=["gain","energy","oracle_gain","increased_gain","decreased_gain"]
    g[cols]=g[cols].mul(g.n/(n*c*len(SEEDS)),axis=0)
    out["expert"]=g.groupby(["arm","expert"],as_index=False)[cols].sum()
    out["channel"]=g.groupby(["arm","channel"],as_index=False)[cols].sum()
    out["feedback"]=g.groupby(["arm","online"],as_index=False)[cols].sum()
    band=b.groupby(["fold","arm","band"],as_index=False).agg(gain=("gain","mean"),n=("n","first"))
    band["positive"]=band.gain>0
    band["gain"]*=band.n/n
    out["bands"]=band.groupby(["arm","band"],as_index=False).agg(gain=("gain","sum"),positive=("positive","sum"),
                                                                 folds=("fold","size"))
    scores=p.groupby("arm").mse.mean()
    for name in ("expert","bands"):
        gains=out[name].groupby("arm").gain.sum()
        np.testing.assert_allclose(gains,scores.base-scores.loc[gains.index],atol=1e-10)
    costs=[]
    for path in root.glob("*/*/fit.json"):
        r=read(path)
        sel=path.with_name("selection.json")
        costs.append(dict(fold=path.parent.parent.name,seed=int(path.parent.name),warm=not sel.exists(),
            train_seconds=r["stats"]["seconds"],matrix_seconds=r["calibration_seconds"],
            selection_seconds=read(sel)["seconds"] if sel.exists() else 0.,**r["parity"]))
    out["cost"]=pd.DataFrame(costs)
    return {name:frame.assign(task=task) for name,frame in out.items()}


def run(tasks):
    results=[analyze(t) for t in tasks]
    files={}
    for key in results[0]:
        path=ROOT/("diagnosis_"+key+".csv")
        pd.concat([r[key] for r in results],ignore_index=True).to_csv(path,index=False)
        files[path.as_posix()]=sha(path)
    write(ROOT/"diagnosis_lock.json",dict(source=sha(__file__),tasks=tasks,files=files))


if __name__=="__main__":
    run(TASKS)
