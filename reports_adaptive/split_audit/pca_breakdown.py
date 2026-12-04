"""Post hoc energy concentration and assignment frequencies after the PCA refit.

Run python -m reports_adaptive.split_audit.pca_breakdown from the repository root.
"""
import numpy as np
import pandas as pd

from adaptive_data import OUT, PLAN
from audit_split_geometry import sample, DEST
from audit_split_pca import ROOT, POOL
from oci_runtime import Bank
from oci_study import DEVICE, read
from replay_adaptive import Archive
from weather_roll_data import BANK


def main():
    t = Archive()
    rows = []
    epochs = []
    for path in sorted(ROOT.glob("2021-*/rotation.json")):
        fold = path.parent.name
        for method,base,bank in (("old",OUT,BANK),("pca",ROOT,path.parent/"bank.pt")):
            t.bank = Bank.load(bank).to(DEVICE)
            states,a,_,_ = sample(t,t.indices(fold,"evaluation"))
            owner = t.bank.owner.cpu().numpy()
            for seed in PLAN["seeds"]:
                root = base/fold/str(seed)
                plan = (read(root/"plans.json")["policies"] if method=="old" else read(root/"policies.json"))["owner_match"]
                for k in POOL:
                    r = read(root/(k+".json"))
                    epochs.append(dict(method=method,fold=fold,seed=seed,expert=k,epoch=r["epoch"],seconds=r["seconds"]))
                for s in np.unique(states):
                    take = states==s
                    groups = plan["states"].get(str(s),{}).get("groups",{})
                    chosen = [groups.get(str(k),{}).get("expert",plan["fallback"]) for k in (0,1)]
                    energies = [np.square(a[take][:,owner[s]==k]).sum(1).mean()/96 for k in (0,1)]
                    rows.append(dict(method=method,fold=fold,seed=seed,state=s,n=int(take.sum()),
                                     slot0=energies[0],slot1=energies[1],expert0=chosen[0],expert1=chosen[1],
                                     mixed=chosen[0]!=chosen[1]))
    rows = pd.DataFrame(rows)
    epochs = pd.DataFrame(epochs)
    rows.to_csv(DEST/"pca_breakdown.csv",index=False)
    epochs.to_csv(DEST/"pca_epochs.csv",index=False)
    for method,g in rows.groupby("method"):
        slot0,slot1,mixed = np.average(g[["slot0","slot1","mixed"]],axis=0,weights=g.n)
        print(method,slot0,slot1,slot0/(slot0+slot1),mixed)
        e = epochs[epochs.method==method]
        print(e.seconds.sum(),e.epoch.value_counts().to_dict())
    paired = pd.read_csv(DEST/"pca_paired.csv")
    pooled = paired[paired.fold=="all"]
    lines = ["# PCA 旋转重训配对表", "",
             "各误差按共同起点等权。增益为参照误差减去候选误差，正值表示候选更好。"
             "区间按月与连续片段配对分块。正收益次数按月与 seed 计数。", ""]
    for seed in ["all","2027","2028","2029"]:
        lines.extend([f"## seed {seed}", "",
                      "|候选|参照|指标|候选误差|参照误差|增益|95% 条件区间|正收益|",
                      "|---|---|---|---:|---:|---:|---:|---:|"])
        for r in pooled[pooled.seed==seed].itertuples():
            lines.append(f"|{r.arm}|{r.reference}|{r.metric}|{r.arm_error:.8f}|{r.reference_error:.8f}|"
                         f"{r.reference_minus_arm:+.8f}|[{r.lower:+.8f}, {r.upper:+.8f}]|"
                         f"{r.positive_fold_seeds}/{r.n_fold_seeds}|")
        lines.append("")
    (DEST/"pca_tables.md").write_text("\n".join(lines),encoding="utf8")


if __name__=="__main__":
    main()
