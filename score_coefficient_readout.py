"""Score bound artifacts only. Do not generate the fresh sample until all gates exist."""
import numpy as np
import pandas as pd
import torch
from adapt_v05 import SEEDS,read
from evaluate_v04 import digest
from experiment import DEVICE,batches
from factorial_v02 import generate
from fit_coefficient_readout import OUT,ARMS,folder
from native import sha,write
from plugin import Plugin
from train_v06 import folder as legacy_folder
from pathlib import Path

FRESH=119872019


@torch.no_grad()
def evaluate(p,ds,mu):
    snap=p.prepare_inference()
    values=[];gains=[]
    errors={}
    def check(key,a,b):
        torch.testing.assert_close(a,b,atol=3e-5,rtol=2e-5)
        errors[key]=max(errors.get(key,0.),float((a-b).abs().max()))
    for x,b,y,o in batches(ds,cfg=p.cfg):
        out=p(x,b)
        im=snap(x,b)
        for k,v in out.items():
            other=im[k]
            if torch.is_tensor(v):
                if v.is_floating_point(): check("audit_prepared",v,other)
                else: assert torch.equal(v,other)
            else: assert v==other
        check("fast_full",out["prediction"],snap(x,b,return_aux=False))
        r=y.double()-b.double()
        truth=torch.as_tensor(mu[o.numpy()],device=b.device,dtype=torch.float64)[:,:,None]
        v=out["raw_components"].double()
        q=out["raw_geometry_columns"].double()
        qt=q.transpose(-1,-2)
        target=q@(qt@truth[:,None])
        signal=(truth-v.sum(1)).square().mean((1,2))
        omission=(truth-target.sum(1)).square().mean((1,2))
        coeff=(target-v).square().mean((2,3))
        check("signal_identity",signal,omission+coeff.sum(1))
        check("membership",q@(qt@v),v)
        check("prediction_sum",out["raw_prediction"].double(),b.double()+v.sum(1))
        gram=torch.einsum("nkhc,nlhc->nkl",v,v)
        check("cross",gram,torch.diag_embed(gram.diagonal(dim1=1,dim2=2)))
        raw=y.double()-out["raw_prediction"].double()
        actual=y.double()-out["prediction"].double()
        gain=(2*r[:,None]*v-v.square()).mean((2,3))
        check("signed_attribution",r.square().mean((1,2))-raw.square().mean((1,2)),gain.sum(1))
        rank=q.ne(0).any(2).sum(2)
        vals=[o.to(b.device),r.square().mean((1,2)),raw.square().mean((1,2)),raw.abs().mean((1,2)),
              actual.square().mean((1,2)),actual.abs().mean((1,2)),omission,coeff.sum(1),signal,
              rank.sum(1),(rank>0).sum(1),out["state_id"]]
        values.append(torch.stack(vals,1).cpu().numpy())
        gains.append(torch.stack((gain,coeff,rank.double()),2).cpu().numpy())
    names="origin base_mse raw_mse raw_mae gated_mse gated_mae omission coefficient_error signal_error raw_R raw_K state".split()
    table=pd.DataFrame(np.concatenate(values),columns=names)
    np.testing.assert_array_equal(table.origin,ds.tensors[3].numpy())
    branches=[]
    for k,g in enumerate(np.concatenate(gains).transpose(1,0,2)):
        branches.append(dict(slot=k,gain=float(g[:,0].mean()),coefficient_error=float(g[:,1].mean()),active_n=int((g[:,2]>0).sum()),negative_n=int((g[:,0]<0).sum())))
    return table,branches,errors


def main():
    # Preflight before opening the new labels: every included system is already selected.
    systems={};receipts=[]
    for seed in SEEDS:
        paths={"v05_space":Path(f"reports_v05/runs/{seed}/dct/SPACE_MATCHED.pt"),
               "v06_cap6":legacy_folder(seed,6)/"selected.pt",**{a:folder(seed,a)/"selected.pt" for a in ARMS}}
        for arm,path in paths.items():
            p=Plugin.load(path)
            assert p.stage.startswith("SELECTED_")
            if arm in ARMS:
                record=read(folder(seed,arm)/"selection.json")
                assert sha(path)==record["selected_sha"] and p.selection==record["selection"]
            systems[seed,arm]=p
            receipts.append(dict(seed=seed,arm=arm,path=path.as_posix(),sha=sha(path),selection=p.selection["id"],dependency=p.dependency_id()))
    fresh=generate(4,FRESH,"core")[0]["test"]
    shared_id=digest(*fresh[0].tensors)
    summaries=[];branches=[];checks=[];effects=[];windows=[]
    ref05=read(Path("reports_v05/results.json"))
    for seed in SEEDS:
        data=generate(4,seed,"core")[0]
        assert all(digest(*d[0].tensors)!=shared_id for d in data.values())
        for split,(ds,_,_,_,mu) in (("development",data["test"]),("fresh",fresh)):
            tables={}
            for arm in ("v05_space","v06_cap6",*ARMS):
                p=systems[seed,arm].to(DEVICE)
                df,bs,err=evaluate(p,ds,mu)
                key=dict(seed=seed,arm=arm,split=split)
                tables[arm]=df
                windows.append(df.assign(**key))
                branches.extend(dict(**key,**row) for row in bs)
                checks.append(dict(**key,**err))
                row=dict(**key,gate=p.gate(),n=len(df),sample_sha=digest(*ds.tensors),
                         **df.drop(columns=["origin","state"]).mean().to_dict())
                summaries.append(row)
                if split=="development" and arm in ("v05_space","v06_cap6"):
                    ref=(next(x["raw_mse"] for x in ref05 if x["seed"]==seed and x["decoder"]=="dct" and x["group"]=="SPACE_MATCHED")
                         if arm=="v05_space" else read(legacy_folder(seed,6)/"score.json")["raw_mse"])
                    assert abs(row["raw_mse"]-ref)<5e-6
            for parent,child in (("v06_cap6","rotated"),("fixed","rotated"),("v05_space","rotated"),("v05_space","fixed")):
                a,b=tables[parent],tables[child]
                for k in ("origin","state","raw_R"): np.testing.assert_array_equal(a[k],b[k])
                np.testing.assert_allclose(a.omission,b.omission,atol=3e-5,rtol=2e-5)
                effects.append(dict(seed=seed,split=split,parent=parent,child=child,**{k+"_reduction":float((a[k]-b[k]).mean()) for k in
                    ("raw_mse","gated_mse","raw_mae","gated_mae","omission","coefficient_error")}))
    for name,rows in (("systems",summaries),("branch_metrics",branches),("paired_effects",effects)):
        pd.DataFrame(rows).to_csv(OUT/(name+".csv"),index=False)
    pd.concat(windows,ignore_index=True).to_csv(OUT/"origin_metrics.csv.gz",index=False,compression="gzip")
    write(OUT/"parity.json",checks)
    write(OUT/"lineage.json",dict(artifacts=receipts,fresh_generator_seed=FRESH,fresh_samples=shared_id,
                                  scope="same 768 independently generated observations shared by all systems"))


if __name__=="__main__":
    main()
