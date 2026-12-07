"""Additive diagnostics on locked validation results. No parameter is selected here."""
import numpy as np
import pandas as pd

from blend_data import ROOT,TASKS,SEEDS
from native import write,sha
from oci_study import read
from train_gain import verify

KEY=["fold","seed","channel","slot"]


def family(s):
    return np.select([s.isin(["mlp","tcn"]),s=="off"],["neural","off"],default="ridge")


def analyze(task):
    root=ROOT/task
    verify(root/"evaluation.json")
    folds=read(root/"policy_lock.json")["folds"]
    p,g,b=[pd.concat([pd.read_csv(root/f/(name+".csv.gz")) for f in folds],ignore_index=True)
           for name in ("origins","groups","bands")]
    n=p.origin.nunique()
    c=g.channel.nunique()
    denom=n*c*len(SEEDS)
    if g.duplicated(KEY+["arm"]).any():
        raise ValueError("Duplicated group")
    g["family"]=family(g.expert)
    g["harm"]=-g.gain.clip(upper=0)
    g["positive"]=g.gain.clip(lower=0)
    g["benefit_vs_static"]=g.gain-g.static_gain
    g["regret"]=g.oracle_gain-g.gain
    g["binary_oracle"]=np.maximum(g.static_gain,g.online_gain)
    if g.regret.min() < -1e-10:
        raise ValueError("Invalid hindsight optimum")
    cols=["gain","harm","positive","static_gain","online_gain","binary_oracle","oracle_gain","regret","benefit_vs_static"]
    g[cols]=g[cols].mul(g.n/denom,axis=0)
    g["groups"]=1
    def totals(keys):
        return g.groupby(["arm"]+keys,as_index=False)[cols+["groups"]].sum()
    out=dict(risk=totals([]),family=totals(["family"]),expert=totals(["expert"]),
             by_channel=totals(["channel"]),by_block_family=totals(["fold","family"]))
    means=p.groupby("arm").mse.mean()
    actual=out["risk"].set_index("arm").gain
    np.testing.assert_allclose(actual,means.base-means.loc[actual.index],atol=1e-10)
    def arm(name):
        return g[g.arm==name].set_index(KEY).sort_index()
    gate=[]
    for old,new in [("adaptive","blend_only"),("match_only","blend")]:
        a,z=arm(old),arm(new)
        pd.testing.assert_frame_equal(a[["start","end","expert","prior"]],z[["start","end","expert","prior"]])
        np.testing.assert_allclose(a.gain,np.where(a.hard,a.online_gain,a.static_gain),atol=1e-12)
        if not z.loc[z.expert!="off","blend"].between(0,1,inclusive="neither").all():
            raise ValueError("Unexpected hard update in continuous arm")
        # Partition all decisions by old action and which endpoint is better in hindsight.
        # Signed residual can be negative if the interior mixture beats both endpoints.
        missed=(~a.hard)&(a.online_gain>a.static_gain)
        mistaken=a.hard&(a.online_gain<a.static_gain)
        tag=np.select([missed,mistaken,a.expert=="off",a.hard],
                      ["missed","mistaken","off","beneficial_open"],default="beneficial_closed_or_tie")
        v=pd.DataFrame(dict(pair=old,category=tag,before=a.gain,after=z.gain,delta=z.gain-a.gain,
            old_shortfall=a.binary_oracle-a.gain,new_signed_shortfall=a.binary_oracle-z.gain,
            new_positive_shortfall=(a.binary_oracle-z.gain).clip(lower=0),
            oracle_regret_before=a.regret,oracle_regret_after=z.regret,blend=z.blend,groups=1))
        gate.append(v.reset_index())
    changes=pd.concat(gate,ignore_index=True)
    for name,keys in [("gate",[]),("gate_by_seed",["seed"]),("gate_by_fold",["fold"])]:
        by=["pair","category",*keys]
        out[name]=changes.groupby(by,as_index=False).agg(
            **{k:(k,"sum") for k in ["before","after","delta","old_shortfall","new_signed_shortfall",
                "new_positive_shortfall","oracle_regret_before","oracle_regret_after","groups"]},
            mean_blend=("blend","mean"))
    # Preserve the exact same geometry; any same-action group must have identical output.
    transitions=[]
    for old,new in [("blend_only","blend"),("unscreened","blend"),("ridge_blend","blend")]:
        a,z=arm(old),arm(new)
        pd.testing.assert_frame_equal(a[["start","end"]],z[["start","end"]])
        same=a.expert==z.expert
        np.testing.assert_allclose(a.gain[same],z.gain[same],atol=1e-11)
        transitions.append(pd.DataFrame(dict(source=old,old=a.expert,new=z.expert,
            old_family=a.family,new_family=z.family,groups=1,before=a.gain,after=z.gain,
            delta=z.gain-a.gain)).reset_index())
    tr=pd.concat(transitions,ignore_index=True)
    for name,by in [("switches",["old","new"]),("switch_families",["old_family","new_family"]),
                    ("switch_by_seed",["seed","old_family","new_family"])]:
        out[name]=tr.groupby(["source",*by],as_index=False)[["groups","before","after","delta"]].sum()
    b["positive"]=b.gain>0
    b["gain"]*=b.n/(n*len(SEEDS))
    out["bands"]=b.groupby(["arm","band"],as_index=False).agg(gain=("gain","sum"),positive=("positive","sum"),
                                                                fold_seeds=("positive","size"))
    np.testing.assert_allclose(out["bands"].groupby("arm").gain.sum().loc[actual.index],actual,atol=1e-10)
    out["fractions"]=g[g.expert!="off"].groupby("arm",as_index=False).agg(
        count=("blend","size"),minimum=("blend","min"),mean=("blend","mean"),maximum=("blend","max"),
        median=("blend","median"),median_support=("support","median"))
    return {k:v.assign(task=task) for k,v in out.items()}


def main():
    results=[analyze(t) for t in TASKS]
    files={}
    for name in results[0]:
        p=ROOT/("diagnosis_"+name+".csv")
        pd.concat([r[name] for r in results],ignore_index=True).to_csv(p,index=False)
        files[p.as_posix()]=sha(p)
    write(ROOT/"diagnosis_lock.json",dict(source=sha(__file__),files=files))


if __name__=="__main__":
    main()
