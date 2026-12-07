"""Inspect actual subspaces without assigning a physical frequency interval to rotated columns."""
import argparse
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

from cross_study import ROOT, TASKS, SEEDS
from gain_runtime import read_plans
from oci_study import read
from train_gain import verify

REFERENCE="weather_DLinear_96"
ALL=[REFERENCE,*TASKS]
BANDS=["low","8-15","16-31","32-95"]


def directory(task):
    return Path("reports_online") if task==REFERENCE else ROOT/task


def folds(task):
    d=directory(task)
    return read(d/"protocol.json")["months"] if task==REFERENCE else read(d/"policy_lock.json")["folds"]


def projectors(t):
    q=np.asarray(t["q"])
    np.testing.assert_allclose(q.T@q,np.eye(8),atol=1e-9,rtol=0)
    out={}
    for band in BANDS:
        start,end=(0,7) if band=="low" else map(int,band.split("-"))
        basis=q if band=="low" else np.eye(end-start+1)
        matrices=[]
        for g in t["groups"]:
            if g["band"]==band:
                v=basis[:,np.asarray(g["cols"])-start]
                matrices.append(v@v.T)
        p=np.stack(matrices)
        np.testing.assert_allclose(p.sum(0),np.eye(len(basis)),atol=1e-9,rtol=0)
        out[band]=p
    return out


def distance(a,b):
    # Each normalized projector is a unit vector in symmetric matrix space.
    # Basis changes inside a group and group permutations do not affect the score.
    def normalized(p):
        return p.reshape(len(p),-1)/np.sqrt(np.trace(p,axis1=1,axis2=2))[:,None]
    overlap=np.square(normalized(a)@normalized(b).T).sum()
    return float(np.clip(1-2*overlap/(len(a)+len(b)),0,1))


def collect(task):
    root=directory(task)
    verify(root/"evaluation.json")
    records,slots,parts,comparisons=[],[],[],[]
    states={}
    for fi,f in enumerate(folds(task)):
        panel=pd.read_csv(root/f/"groups.csv.gz")
        for seed in SEEDS:
            m=read_plans(root/f/str(seed))
            with np.load(root/f/f"evaluation_{seed}.npz") as ev:
                high,power=ev["high"],ev["power_high"]
                n=int(ev["n"])
                np.testing.assert_array_equal(ev["channels"],m["channels"])
            low=panel[panel.seed==seed].groupby(["arm","channel"])[["gain","high_gain"]].sum()
            for c,label in enumerate(m["channels"]):
                ident=dict(task=task,fold=f,seed=seed,channel=label,position=c,n=n)
                t=m["plans"]["cal"][c]
                actual=projectors(t)
                fixed=projectors(m["plans"]["cal_fixed"][c])
                ridge=projectors(m["plans"]["cal_ridge"][c])
                if any(distance(actual[b],ridge[b])>1e-10 for b in BANDS):
                    raise ValueError("Ridge changed the partition")
                states[f,seed,c]=actual
                for band,p in actual.items():
                    gs=[g for g in t["groups"] if g["band"]==band]
                    diag=p.diagonal(axis1=1,axis2=2)
                    mixed=1-np.square(diag).sum()/p.shape[1]
                    noncontig=[max(g["cols"])-min(g["cols"])+1!=len(g["cols"]) for g in gs]
                    records.append(dict(**ident,band=band,K=len(p),K_total=len(t["groups"]),
                        ranks="+".join(map(str,sorted(map(lambda g:len(g["cols"]),gs)))),
                        mixed_fraction=mixed,noncontiguous=sum(noncontig),groups=len(gs),
                        vs_fixed=distance(p,fixed[band])))
                    if fi:
                        old=states[folds(task)[fi-1],seed,c][band]
                        comparisons.append(dict(**ident,band=band,reference="previous_block",
                            distance=distance(p,old),K_changed=len(p)!=len(old)))
                    for i,g in enumerate(gs):
                        slots.append(dict(**ident,band=band,slot=i,rank=len(g["cols"]),action=g["action"],
                            initial_alpha=g["alpha"],columns=" ".join(map(str,g["cols"])),
                            low_dct_projector_diagonal=" ".join(f"{v:.8g}" for v in diag[i]) if band=="low" else ""))
                for arm,source in [("online","cal"),("online_ridge","cal_ridge"),("cal","cal"),("cal_ridge","cal_ridge")]:
                    gains={b:0. for b in BANDS}
                    gains["low"]=low.loc[(arm,label),"gain"]
                    for g in m["plans"][source][c]["groups"]:
                        if g["band"]=="low":
                            continue
                        ix=np.asarray(g["cols"])-8
                        a,j=g["alpha"],g["action"]
                        gains[g["band"]]+=a*(high[c,j,ix]+(1-a)*power[c,j,ix]).sum()
                    np.testing.assert_allclose(sum(gains[b] for b in BANDS[1:]),low.loc[(arm,label),"high_gain"],atol=1e-11)
                    parts.extend(dict(**ident,arm=arm,band=b,gain=v) for b,v in gains.items())
    return states,records,slots,parts,comparisons


def main(tasks):
    states={}
    records,slots,parts,pairs=[],[],[],[]
    for task in tasks:
        states[task],r,s,p,k=collect(task)
        records.extend(r); slots.extend(s); parts.extend(p); pairs.extend(k)
    for a,b in combinations(tasks,2):
        if a.split("_")[0]!=b.split("_")[0]:
            continue
        # Weather native names differ but the verified field mapping preserves order.
        if states[a].keys()!=states[b].keys():
            raise ValueError("Unpaired task geometry")
        for key,aa in states[a].items():
            f,seed,c=key
            for band,x in aa.items():
                y=states[b][key][band]
                pairs.append(dict(task=a,fold=f,seed=seed,position=c,band=band,reference=b,
                                  distance=distance(x,y),K_changed=len(x)!=len(y)))
    r,p,d=map(pd.DataFrame,(records,parts,pairs))
    d["changed"]=d.distance>1e-9
    frames={"geometry":r,"slots":pd.DataFrame(slots),"band_channels":p,"distances":d}
    frames["geometry_summary"]=r.groupby(["task","band"],as_index=False).agg(
        K_mean=("K","mean"),K_min=("K","min"),K_max=("K","max"),total_mean=("K_total","mean"),
        total_min=("K_total","min"),total_max=("K_total","max"),mixed_fraction=("mixed_fraction","mean"),
        noncontiguous=("noncontiguous","sum"),groups=("groups","sum"),vs_fixed=("vs_fixed","mean"))
    frames["distance_summary"]=d.groupby(["task","reference","band"],as_index=False).agg(
        count=("changed","size"),changed=("changed","mean"),K_changed=("K_changed","mean"),distance=("distance","mean"))
    g=p.groupby(["task","fold","seed","arm","band"],as_index=False).agg(gain=("gain","mean"),n=("n","first"))
    frames["band_by_fold_seed"]=g
    avg=g.groupby(["task","fold","arm","band"],as_index=False).agg(gain=("gain","mean"),n=("n","first"))
    avg["win"]=avg.gain>0
    avg["weighted"]=avg.gain*avg.n
    b=avg.groupby(["task","arm","band"],as_index=False).agg(weighted=("weighted","sum"),n=("n","sum"),
             positive_folds=("win","sum"),folds=("win","size"),worst=("gain","min"))
    b["gain"]=b.weighted/b.n
    frames["band_summary"]=b
    for name,frame in frames.items():
        compressed=name in ("geometry","slots","distances","band_channels")
        path=ROOT/(name+(".csv.gz" if compressed else ".csv"))
        frame.to_csv(path,index=False,compression=dict(method="gzip",mtime=0) if compressed else None)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tasks",nargs="*")
    main(parser.parse_args().tasks or ALL)
