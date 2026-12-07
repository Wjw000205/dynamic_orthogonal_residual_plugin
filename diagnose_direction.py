"""Post-selection attribution. No diagnostic reads feed back into the policies."""
from pathlib import Path

import numpy as np
import pandas as pd

from blend_data import TASKS, SEEDS, Data
from native import sha, write
from oci_study import read
from train_gain import verify

ROOT = Path("reports_direction")
KEY = ["task","fold","seed","channel","left","right"]


def main():
    files = {Path(__file__).name:sha(__file__)}
    for path in (ROOT/"summary_lock.json",Path("reports_blend/summary_lock.json")):
        verify(path)
        files[path.as_posix()] = sha(path)
    def save(name,frame):
        path = ROOT/(name+".csv")
        frame.to_csv(path,index=False)
        files[path.as_posix()] = sha(path)

    costs,curves,groups = [],[],[]
    for task in sorted(TASKS):
        d = Data(task)
        for name in ("training_lock","policy_lock","evaluation"):
            lock = ROOT/task/(name+".json")
            verify(lock)
            files[lock.as_posix()] = sha(lock)
        for f in d.folds:
            folder = ROOT/task/f
            groups.append(pd.read_csv(folder/"groups.csv.gz").assign(task=task))
            for seed in SEEDS:
                r = read(folder/str(seed)/"fit.json")
                s = r["stats"]
                key = dict(task=task,fold=f,seed=seed)
                costs.append(dict(**key,total_seconds=s["seconds"],middle_seconds=s["mid_phase"]["seconds"],
                                  middle_params=s["params"]["mid_phase"],**r["parity"]))
                for expert in ("mlp","tcn","mid_phase"):
                    if s[expert]["steps"]!=144 or len(s[expert]["curve"])!=6:
                        raise ValueError("Incomplete fit")
                    curves.extend(dict(**key,expert=expert,**row) for row in s[expert]["curve"])
    save("costs",pd.DataFrame(costs))
    save("curves",pd.DataFrame(curves))
    g = pd.concat(groups,ignore_index=True)
    g["wrong"] = np.where((g.gain<0)&(g.inner<=0),-g.gain,0.)
    g["over"] = np.where((g.gain<0)&(g.inner>0),-g.gain,0.)
    g["positive"] = g.gain.clip(lower=0)
    g["middle"] = (g.expert=="mid_phase").astype(int)
    g["eligible"] = ((g.left<32)&(g.right>8)).astype(int)
    g["silent"] = (g.active==0).astype(int)
    g["selected_live"] = ((g.middle>0)&(g.active>0)).astype(int)
    measures = ["wrong","over","positive","gain"]
    counts = ["middle","eligible","selected_live","silent","exits","returns"]
    fold = g.groupby(["task","arm","fold","seed","n"])[measures+counts].sum().reset_index()
    save("mechanism_by_fold_seed",fold)
    rows = []
    for (task,arm),part in fold.groupby(["task","arm"]):
        row = dict(task=task,arm=arm,**part[counts].sum().to_dict())
        row.update(zip(measures,np.average(part[measures],axis=0,weights=part.n)))
        rows.append(row)
    risks = pd.DataFrame(rows)
    summary = pd.read_csv(ROOT/"summary.csv")
    joined = risks.merge(summary,on=["task","arm"],validate="one_to_one")
    np.testing.assert_allclose(joined.gain,joined.mse_gain,atol=1e-10)
    save("mechanism",risks)

    # Align the original groups and check that the marginal effect of adding the
    # specialist is zero wherever it was not selected.
    full = g[g.arm=="full"].set_index(KEY).sort_index()
    ref = g[g.arm=="rematch"].set_index(KEY).sort_index()
    np.testing.assert_array_equal(full.index,ref.index)
    diff = full.gain-ref.gain
    np.testing.assert_allclose(diff[full.middle==0],0.,atol=1e-12)
    selected = full[full.middle==1].copy()
    selected["vs_rematch"] = diff.loc[selected.index]
    selected["previous"] = ref.expert.loc[selected.index]
    save("middle_selections",selected.reset_index())
    # Attribute paired changes to old -> new action transitions. Denominators
    # include unchanged groups and all evaluation origins of the task.
    guard = g[g.arm=="guard"].set_index(KEY).sort_index()
    np.testing.assert_array_equal(guard.index,ref.index)
    switched = guard.expert != ref.expert
    np.testing.assert_allclose(guard.gain[~switched],ref.gain[~switched],atol=1e-12)
    switches = ref[switched].copy()
    switches["from_expert"] = guard.expert.loc[switches.index]
    switches["vs_guard"] = switches.gain-guard.gain.loc[switches.index]
    switches = switches.reset_index()
    mass = fold[fold.arm=="guard"].groupby("task").n.sum()
    switches["contribution"] = switches.vs_guard*switches.n/switches.task.map(mass)
    save("switches",switches)
    transitions = switches.groupby(["task","from_expert","expert"]).agg(
        groups=("gain","size"),contribution=("contribution","sum")).reset_index()
    save("transitions",transitions)
    totals = transitions.groupby("task").contribution.sum()
    means = summary.pivot(index="task",columns="arm",values="mse")
    np.testing.assert_allclose(totals.reindex(means.index,fill_value=0),means.guard-means.rematch,atol=1e-10)
    # Revisit exactly the adverse groups identified in the preceding audit.
    path = Path("reports_blend/geometry_audit/transfer/groups.csv.gz")
    files[path.as_posix()] = sha(path)
    prior = pd.read_csv(path)
    pick = prior[(prior.arm=="blend") & (
        ((prior.task=="ETTh1_DLinear_96") & (prior.fold=="block01") &
         (prior.channel=="HULL") & (prior["first"]==0) & (prior["last"]==0)) |
        ((prior.task=="ETTh1_PatchTST_96") & (prior.fold=="block02") &
         prior.channel.isin(["HUFL","MUFL"]) & (prior.cause=="none_aligned")))]
    keys = pick.rename(columns={"first":"left"}).assign(right=pick["last"]+1)[KEY]
    case = g[g.arm!="full_hf"].merge(keys,on=KEY,validate="many_to_one")
    if len(case)!=5*len(keys):
        raise ValueError("Missing original group")
    save("failure_cases",case)
    prior = pd.read_csv("reports_blend/summary.csv")
    old = summary[summary.arm.isin(["base","blend","blend_only"])].merge(
        prior,on=["task","arm"],suffixes=("_fresh","_archive"),validate="one_to_one")
    save("archive_comparison",old[["task","arm","mse_fresh","mse_archive","mae_fresh","mae_archive"]])
    write(ROOT/"diagnosis_lock.json",dict(files=files))


if __name__=="__main__":
    main()
