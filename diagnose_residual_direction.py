"""Post-hoc replay of vector length and direction errors in the fixed, routed union."""
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from adapt_v05 import read
from diagnose_independence import FRESH, OUT as ARCHIVE
from evaluate_v04 import digest
from experiment import DEVICE, batches
from factorial_v02 import generate
from native import sha, write
from plugin import Plugin

OUT = Path("reports_residual_direction")


def decompose(pred, target):
    pred_len = pred.norm(dim=1)
    target_len = target.norm(dim=1)
    dot = (pred * target).sum(1)
    length = (pred_len - target_len).square()
    direction = 2 * (pred_len * target_len - dot)
    squared = (pred - target).square().sum(1)
    torch.testing.assert_close(length + direction, squared, atol=1e-12, rtol=1e-12)
    assert (direction >= -1e-12).all()
    return pred_len, target_len, dot, length, direction.clamp_min(0), squared


@torch.no_grad()
def replay(model, bank, sample):
    ds, _, _, _, mu = sample
    chunks = []
    # A common dense orthogonal change of coordinates; includes mixing, not just permutations.
    q, _ = torch.linalg.qr(torch.randn(8, 8, dtype=torch.float64,
                             generator=torch.Generator().manual_seed(91)))
    q = q.to(DEVICE)
    for x,b,y,o in batches(ds,cfg=model.cfg):
        aux = model(x,b)
        state = aux["state_id"]
        u = bank[state]
        delta = aux["components"].double().sum(1)
        oracle = torch.as_tensor(mu[o.numpy()], device=DEVICE, dtype=torch.float64)[:,:,None]
        assert u.shape[2] == 8 and delta.shape[2] == 1
        pred = (u.mT @ delta).squeeze(-1)
        target = (u.mT @ oracle).squeeze(-1)
        pl, tl, dot, length, angle, total = decompose(pred,target)
        rotated = decompose(pred @ q, target @ q)
        for a,b_rot in zip((length,angle,total),rotated[3:]):
            torch.testing.assert_close(a,b_rot,atol=1e-12,rtol=1e-12)
        n = delta.shape[1]*delta.shape[2]
        mag = (pred.abs()-target.abs()).square().sum(1)
        sign = (4*(pred*target).abs()*((pred*target)<0)).sum(1)
        torch.testing.assert_close(mag+sign,total,atol=1e-12,rtol=1e-12)
        gain = torch.zeros_like(pl)
        nonzero = pl>0
        gain[nonzero] = dot[nonzero].clamp_min(0)/pl[nonzero].square()
        best_scale = (gain[:,None]*pred-target).square().sum(1)
        assert (best_scale <= total+1e-12).all()
        cos = torch.full_like(pl,float("nan"))
        valid = nonzero & (tl>0)
        cos[valid] = dot[valid]/(pl[valid]*tl[valid])
        obs = (aux["prediction"].double()-y.double()).square().mean((1,2))
        cols = dict(origin=o, state=state, pred_len=pl, target_len=tl, cos=cos,
                    target_energy=tl.square()/n, length=length/n, direction=angle/n, total=total/n,
                    coordinate_mag=mag/n, sign=sign/n, oracle_scale_error=best_scale/n, deployed_mse=obs)
        chunks.append(pd.DataFrame({k:v.cpu().numpy() for k,v in cols.items()}))
    frame = pd.concat(chunks,ignore_index=True)
    assert np.array_equal(frame.origin,ds.tensors[3].numpy())
    return frame


def summary(df):
    total = df.total.sum()
    return dict(n=len(df),length=df.length.mean(),direction=df.direction.mean(),total=df.total.mean(),
                length_pct=100*df.length.sum()/total,direction_pct=100*df.direction.sum()/total,
                pred_len=df.pred_len.mean(),target_len=df.target_len.mean(),
                length_bias=(df.pred_len-df.target_len).mean(),over_pct=100*(df.pred_len>df.target_len).mean(),
                mean_cos=df.cos.mean(),undefined_cos=int(df.cos.isna().sum()),
                relative_error_pct=100*total/df.target_energy.sum(),
                oracle_scale_error=df.oracle_scale_error.mean(),
                max_scale_reduction_pct=100*(1-df.oracle_scale_error.sum()/total),
                coordinate_mag=df.coordinate_mag.mean(),sign=df.sign.mean(),deployed_mse=df.deployed_mse.mean())


def tails(df, key):
    rows=[]
    for metric in ("total","deployed_mse"):
        ranked=df.sort_values([metric,"origin"],ascending=[False,True])
        for pct in (1,5,10):
            n=int(np.ceil(len(df)*pct/100))
            top=ranked.iloc[:n]
            rows.append(dict(**key,metric=metric,top_pct=pct,top_n=n,n=len(df),
                        cutoff=top[metric].min(),error_share_pct=100*top[metric].sum()/df[metric].sum(),
                        top_direction_pct=100*top.direction.sum()/top.total.sum()))
    return rows


def main():
    records=read(ARCHIVE/"admitted.json")
    seeds=(2027,2028,2029)
    assert len(records)==15 and len({(r["seed"],r["arm"]) for r in records})==15
    old=pd.read_csv("reports_residual_sign/per_seed.csv").set_index(["seed","arm"])
    fresh=generate(4,FRESH,"core")[0]["test"]
    fresh_sha=digest(*fresh[0].tensors)
    assert fresh_sha==read(ARCHIVE/"score_checks.json")["data_sha"]
    frames,edges,source=[],[],[]
    for seed in seeds:
        data=generate(4,seed,"core")[0]
        matching=read(Path(f"reports_cap1_control/runs/{seed}/cap1_fixed/matching.json"))
        sums={s:digest(*data[s][0].tensors) for s in ("fit","select")}
        assert all(v==matching["samples"][s] for s,v in sums.items())
        selected=[r for r in records if r["seed"]==seed]
        base=next(r for r in selected if r["arm"]=="shared")
        assert sha(Path(base["path"]))==base["sha"]
        parent=Plugin.load(base["path"])
        assert all(r==8 for r in parent.ranks)
        bank=parent.union.double().to(DEVICE)
        for item in selected:
            arm=item["arm"]
            assert sha(Path(item["path"]))==item["sha"]
            p=Plugin.load(item["path"]).to(DEVICE)
            assert p.gate() and p.selection["id"]==item["selection"]
            source.append(dict(seed=seed,arm=arm,checkpoint=item["sha"],geometry=base["sha"],
                               selection=item["selection"],fit=sums["fit"],select=sums["select"],holdout=fresh_sha))
            for split,sample in (("fit",data["fit"]),("select",data["select"]),("holdout",fresh)):
                frame=replay(p,bank,sample)
                if split=="fit":
                    cut=frame.pred_len.quantile([.25,.5,.75]).to_numpy()
                    edges.append(dict(seed=seed,arm=arm,q25=cut[0],q50=cut[1],q75=cut[2]))
                frame["length_bin"]=np.searchsorted(cut,frame.pred_len,side="right")+1
                if split=="holdout":
                    ref=old.loc[seed,arm]
                    for name,col in (("coordinate_mag","signal_coeff_mag_error"),("sign","signal_coeff_sign_penalty"),
                                     ("deployed_mse","mse")):
                        np.testing.assert_allclose(frame[name].mean(),ref[col],atol=1e-12,rtol=0)
                frames.append(frame.assign(seed=seed,arm=arm,split=split))
    all_rows=pd.concat(frames,ignore_index=True)
    assert not all_rows.duplicated(["arm","seed","split","origin"]).any()
    OUT.mkdir(exist_ok=True)
    for name,keys in (("by_seed",["arm","split","seed"]),("by_split",["arm","split"]),
                      ("by_state",["arm","split","seed","state"]),("by_length_bin",["arm","split","seed","length_bin"])):
        rows=[dict(**dict(zip(keys,key)),**summary(v)) for key,v in all_rows.groupby(keys)]
        pd.DataFrame(rows).to_csv(OUT/(name+".csv"),index=False)
    tail=[]
    for (arm,split,seed),df in all_rows.groupby(["arm","split","seed"]):
        tail.extend(tails(df,dict(arm=arm,split=split,seed=seed)))
    for arm,df in all_rows[all_rows.split=="holdout"].groupby("arm"):
        assert (df.groupby("origin").size()==3).all()
        by_origin=df.groupby("origin",as_index=False)[["total","direction","deployed_mse"]].mean()
        tail.extend(tails(by_origin,dict(arm=arm,split="holdout",seed="three_model_mean")))
    pd.DataFrame(tail).to_csv(OUT/"tails.csv",index=False)
    pd.DataFrame(edges).to_csv(OUT/"fit_bin_edges.csv",index=False)
    all_rows.to_csv(OUT/"origin_metrics.csv.gz",index=False)
    write(OUT/"lineage.json",dict(code=sha(Path(__file__)),protocol=sha(OUT/"protocol.md"),
          base_commit="eba6fd6fa506101ea27598dd4ecb117d7ee540b0",holdout_seed=FRESH,models=source))


if __name__=="__main__":
    main()
