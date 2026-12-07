"""Compare the exploratory persistence rule to original locked forecasts."""
import numpy as np
import pandas as pd

from k_data import ROOT,TASKS
from native import sha,write
from oci_study import read
from persistent_k import OUT
from summarize_adaptive import paired_intervals,seed_effects
from train_gain import verify

REFS=["adaptive","fixed","seven","online","online_ridge","base"]


def main():
    stats,intervals,results,details=[],[],{},[]
    for task in TASKS:
        d=OUT/task
        verify(d/"policy_lock.json")
        verify(d/"evaluation.json")
        root=ROOT/task
        for k in ["controls","evaluation"]:
            verify(root/(k+".json"))
        frames=[pd.read_csv(d/"origins.csv.gz")]
        for f in read(root/"policy_lock.json")["folds"]:
            for name,refs in [("origins",["adaptive","fixed","seven","base"]),("controls",["online","online_ridge"])]:
                df=pd.read_csv(root/f/(name+".csv.gz"))
                frames.append(df[df.arm.isin(refs)])
        panel=pd.concat(frames,ignore_index=True)
        keys=["fold","seed","origin"]
        if panel.duplicated(keys+["arm"]).any() or not (panel.groupby(keys).size()==len(REFS)+1).all():
            raise ValueError("Unmatched predictions")
        tables={}
        for name,by in [("summary",[]),("by_seed",["seed"]),("by_fold",["fold"]),("by_fold_seed",["fold","seed"])]:
            g=panel.groupby(by+["arm"])
            tables[name]=g[["mse","mae"]].mean().join(g.origin.nunique().rename("n_origins")).reset_index()
            results.setdefault(name,[]).append(tables[name].assign(task=task))
        pairs=[("persistent",ref,m) for ref in REFS for m in ("mse","mae")]
        effects=seed_effects(tables["by_fold_seed"],tables["by_seed"],pairs)
        ci,_=paired_intervals(panel,pairs,effects)
        intervals.append(ci.drop(columns="primary").assign(task=task))
        for ref in REFS:
            e=effects[(effects.reference==ref)&(effects.metric=="mse")]
            seeds=e[e.fold=="all"].reference_minus_arm
            g=e[e.fold!="all"].groupby("fold")[["reference_minus_arm","n_origins"]].mean()
            x,n=g.reference_minus_arm,g.n_origins
            loo=((x*n).sum()-x*n)/(n.sum()-n)
            stats.append(dict(task=task,reference=ref,gain=seeds.mean(),seed_wins=int((seeds>0).sum()),
                fold_wins=int((x>0).sum()),folds=len(x),loo_min=loo.min(),
                stable=bool((seeds>0).all() and (x>0).mean()>.5 and loo.min()>0)))
        p=pd.read_csv(d/"partitions.csv",keep_default_na=False)
        overlaps=[]
        for _,g in p.groupby(["seed","channel"]):
            sets=[set(s.split()) for s in g.sort_values("fold").cuts]
            overlaps.extend(len(a&b)/len(a|b) if a|b else 1. for a,b in zip(sets,sets[1:]))
        details.append(dict(task=task,mean_K=p.K.mean(),min_K=p.K.min(),max_K=p.K.max(),
                            proposed_K=p.proposal_K.mean(),jaccard=np.mean(overlaps),online=p.online.mean()))
    results.update(stability=[pd.DataFrame(stats)],paired=intervals,geometry=[pd.DataFrame(details)])
    files={}
    for name,frames in results.items():
        path=OUT/(name+".csv")
        pd.concat(frames,ignore_index=True).to_csv(path,index=False)
        files[path.as_posix()]=sha(path)
    write(OUT/"summary_lock.json",dict(source=sha(__file__),files=files))


if __name__=="__main__":
    main()
