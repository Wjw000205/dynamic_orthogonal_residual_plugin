"""Post-hoc sign and magnitude audit on the already observed independence holdout."""
from pathlib import Path
import pandas as pd
import torch

from adapt_v05 import read
from diagnose_independence import OUT,FRESH
from evaluate_v04 import digest
from experiment import DEVICE,batches
from factorial_v02 import generate
from native import sha
from plugin import Plugin


@torch.no_grad()
def main():
    splits,axes=generate(4,FRESH,"core")
    ds,state,_,_,mu=splits["test"]
    assert digest(*ds.tensors)==read(OUT/"score_checks.json")["data_sha"]
    models=read(OUT/"admitted.json")
    archived=pd.read_csv(OUT/"systems.csv").query("split=='fresh'").set_index(["seed","arm"])
    records=[]
    for item in models:
        seed,arm=item["seed"],item["arm"]
        assert sha(Path(item["path"]))==item["sha"]
        model=Plugin.load(item["path"]).to(DEVICE)
        assert model.selection["id"]==item["selection"] and model.gate()
        shared=next(m for m in models if m["seed"]==seed and m["arm"]=="shared")
        bank=Plugin.load(shared["path"]).union.double().to(DEVICE)
        sums={}
        def add(name,value):
            sums[name]=sums.get(name,0.)+float(value)
        def signs(prefix,p,t):
            valid=(t!=0)&(p!=0)
            opposite=(p*t<0)
            add(prefix+"_correct",((p*t)>0).sum())
            add(prefix+"_valid",valid.sum())
            add(prefix+"_zeros",(~valid).sum())
            err=(p-t).square()
            mag=(p.abs()-t.abs()).square()
            sign=4*(p*t).abs()*opposite
            torch.testing.assert_close(err,mag+sign)
            add(prefix+"_mag",mag.sum())
            add(prefix+"_sign",sign.sum())
            add(prefix+"_err",err.sum())
            add(prefix+"_wrong_case_err",err[opposite].sum())
        for x,b,y,o in batches(ds,cfg=model.cfg):
            out=model(x,b)
            correction=out["components"].double().sum(1)
            pred=out["prediction"].double()
            e=y.double()-b.double()
            signal=torch.as_tensor(mu[o.numpy()],device=DEVICE,dtype=torch.float64)[:,:,None]
            u=bank[out["state_id"]]
            add("oracle_mse",(e-u@(u.mT@signal)).square().sum())
            coeff=u.mT@correction
            for name,t in (("signal",signal),("obs",e)):
                c=u.mT@t
                signs(name+"_coeff",coeff,c)
                signs(name+"_time",correction,t)
                add(name+"_energy",t.square().sum())
                add(name+"_omit",(t-u@c).square().sum())
            # Four active directions of the known generator, fixed cosine sign convention.
            ax=torch.as_tensor(axes,device=DEVICE,dtype=torch.float64)
            j=torch.as_tensor(state[o.numpy()],device=DEVICE)
            true_basis=ax.T[(4*j[:,None])+torch.arange(4,device=DEVICE)].transpose(1,2)
            signs("active_true_coeff",true_basis.mT@correction,true_basis.mT@signal)
            add("mse",(pred-y.double()).square().sum())
            add("noise",(e-signal).square().sum())
            add("wins",((pred-y.double()).square().mean((1,2))<e.square().mean((1,2))).sum())
        entries=ds.tensors[2].numel()
        row=dict(seed=seed,arm=arm,source_sha=item["sha"],mse=sums["mse"]/entries,
                 oracle_projected_signal_mse=sums["oracle_mse"]/entries,base=sums["obs_energy"]/entries,noise=sums["noise"]/entries,win_pct=100*sums["wins"]/len(ds))
        assert abs(row["mse"]-archived.loc[(seed,arm),"gated_mse"])<5e-6
        for name in ("signal","obs"):
            row[name+"_coverage_pct"]=100*(1-sums[name+"_omit"]/sums[name+"_energy"])
            row[name+"_omit"]=sums[name+"_omit"]/entries
        for key in ("signal_coeff","obs_coeff","signal_time","obs_time","active_true_coeff"):
            row[key+"_sign_accuracy_pct"]=100*sums[key+"_correct"]/sums[key+"_valid"]
            row[key+"_zeros"]=int(sums[key+"_zeros"])
            row[key+"_sign_penalty"]=sums[key+"_sign"]/entries
            row[key+"_mag_error"]=sums[key+"_mag"]/entries
            row[key+"_wrong_case_error"]=sums[key+"_wrong_case_err"]/entries
        assert abs(row["signal_coeff_sign_penalty"]+row["signal_coeff_mag_error"]-archived.loc[(seed,arm),"coefficient_error"])<5e-6
        records.append(row)
    result=pd.DataFrame(records)
    dest=Path("reports_residual_sign")
    dest.mkdir(exist_ok=True)
    result.to_csv(dest/"per_seed.csv",index=False)
    means=result.groupby("arm").mean(numeric_only=True)
    for key in ("signal_coeff","obs_coeff","signal_time","obs_time","active_true_coeff"):
        total=means[key+"_sign_penalty"]+means[key+"_mag_error"]
        means[key+"_sign_error_share_pct"]=100*means[key+"_sign_penalty"]/total
    means["mse_reduction_pct"]=100*(1-means.mse/means.base)
    means.drop(columns="seed").to_csv(dest/"means.csv")
    print(means.T.to_string())


if __name__=="__main__":
    main()
