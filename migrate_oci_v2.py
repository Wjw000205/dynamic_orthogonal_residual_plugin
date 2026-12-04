"""Verify archived inputs and compare migrated predictors on the entire original select split."""
from dataclasses import replace
from pathlib import Path

import pandas as pd
import torch

from component_v06 import atomic_save
from diagnose_oci_budget import template
from diagnose_oci_mechanism import directory, restore
from factorial_v02 import generate
from native import sha,write
from oci_runtime import Bank,BANK_VERSION,ModelSpec,Model,load_predictor
from oci_study import ROOT as OLD,PRIMARY,DEVICE,read,FrozenBank
from score_oci import admit

OUT = Path("reports_oci_v2")


@torch.no_grad()
def main():
    admit()
    diag = OLD/"diagnosis"
    for prefix in ("","budget_"):
        lock = diag/(prefix+"lock.json")
        rec = read(diag/(prefix+"receipt.json"))
        assert sha(lock)==rec["lock"] and sha(diag/(prefix+"origins.csv.gz"))==rec["origins"]
        for r in read(lock).get("new",read(lock).get("checkpoints",[])):
            assert sha(directory(r["seed"],r["arm"])/"selected.pt")==r["sha"]
    rows,historical = [],[]
    budget = read(diag/"budget_protocol.json")
    joined = generate(4,budget["confirmation_seed"],"core")[0]["test"]
    reference = pd.read_csv(diag/"budget_by_seed.csv").set_index(["seed","arm"])
    for seed in PRIMARY:
        folder = OUT/"core"/str(seed)
        oldbank = OLD/f"bank-{seed}.pt"
        bpath = OUT/"banks"/f"core-{seed}.pt"
        data = torch.load(oldbank,map_location="cpu",weights_only=True)
        meta = dict(data["meta"],channels=("target","role2","role3","other"),targets=("target",),scale="generator_native",
                    scaler_mean=[0.]*4,scaler_scale=[1.]*4,source_bank=sha(oldbank))
        if not bpath.exists():
            atomic_save(bpath,dict(version=BANK_VERSION,meta=meta,tensors=data["tensors"]))
        existing = torch.load(bpath,map_location="cpu",weights_only=True)
        assert existing["meta"]==meta and all(torch.equal(t,existing["tensors"][k]) for k,t in data["tensors"].items())
        bank = Bank.load(bpath).to(DEVICE)
        histbank = FrozenBank.load(oldbank).to(DEVICE)
        x,b = [v.to(DEVICE) for v in generate(4,seed,"core")[0]["select"][0].tensors[:2]]
        for oldname,kind,filename in (("role_A","initial","initial"),("role_full","role_full","role_full"),
                                      ("role_frozen_mlp","role_frozen_mlp","base_only")):
            source = directory(seed,oldname)/"selected.pt"
            state = torch.load(source,map_location="cpu",weights_only=True)["state"]
            hist = restore(seed,oldname) if kind!="role_frozen_mlp" else template(seed,oldname,histbank)
            hist.load_state_dict(state)
            hist.eval()
            spec = ModelSpec(meta["channels"],meta["targets"],16,len(bank.support),sha(bpath),meta["scale"],kind,hidden=27)
            net = Model(spec).to(DEVICE).eval()
            net.encoder.load_state_dict(hist.encoder.state_dict())
            net.initial.load_state_dict(hist.initial.state_dict())
            net.enabled.copy_(hist.enabled)
            if kind=="role_full":
                net.structured.blocks.load_state_dict(hist.blocks.state_dict())
                net.structured.radial.load_state_dict(hist.radial.state_dict())
            if kind=="role_frozen_mlp":
                net.base.net.load_state_dict(hist.direct.net.state_dict())
            provenance = dict(archive=sha(source),encoder_and_initial=sha(directory(seed,"role_A")/"selected.pt"),
                              seed=seed,geometry=sha(bpath),protocol=sha(OUT/"protocol.json"))
            dest = folder/(filename+".pt")
            if not dest.exists():
                net.save(dest,provenance)
            assert torch.load(dest,map_location="cpu",weights_only=True)["provenance"]==provenance
            predictor = load_predictor(dest,bpath,DEVICE)
            maxima = {}
            for xt,bt in zip(x.split(64),b.split(64)):
                g = bank(xt,bt)
                oldg = histbank(xt,bt)
                assert torch.equal(oldg.state,g.state)
                z = hist.encoder(xt,bt)
                a0 = oldg.columns().mT@hist.initial(z).squeeze(-1)
                if kind=="role_frozen_mlp":
                    final = hist(xt,bt,oldg,True)
                    pred = hist(xt,bt,oldg)
                    parts = (oldg.columns()[:,None]*oldg.masks()[:,:,None])@final[:,None]
                else:
                    o = hist(xt,bt,oldg,True)
                    pred,parts,final = o["final_prediction"],o["component_predictions"],o["final_coefficients"]
                new = predictor.predict(xt,bt,spec.channels,spec.targets,True)
                for key,left,right in (("Z",z,predictor.model.encoder(xt,bt)),("initial",a0,new["raw_initial_coefficients"]),
                                       ("a",final,new["final_coefficients"]),("parts",parts,new["component_predictions"]),
                                       ("prediction",pred,new["prediction"])):
                    torch.testing.assert_close(left,right,atol=2e-6,rtol=1e-5)
                    maxima[key] = max(maxima.get(key,0),float((left-right).abs().max()))
            rows.append(dict(kind=kind,n=len(x),sha=sha(dest),**provenance,**maxima))
            hx,hb,hy=[v.to(DEVICE) for v in joined[0].tensors[:3]]
            mu=torch.as_tensor(joined[-1],device=DEVICE).unsqueeze(-1)
            errors=[]
            for ix in torch.arange(len(hx),device=DEVICE).split(64):
                pred=predictor.predict(hx[ix],hb[ix],spec.channels,spec.targets).double()
                coeff=bank(hx[ix],hb[ix]).columns().double().mT@(pred-hb[ix]-mu[ix])
                errors.append(torch.stack((coeff.square().sum((1,2))/spec.horizon,(pred-hy[ix]).square().mean((1,2))),1))
            signal,mse=torch.cat(errors).mean(0).tolist()
            ref=reference.loc[(seed,oldname)]
            assert abs(signal-ref.signal)<2e-7 and abs(mse-ref.mse)<2e-7
            historical.append(dict(seed=seed,arm=oldname,signal=signal,mse=mse,signal_difference=signal-ref.signal,
                                   mse_difference=mse-ref.mse,origin_count=len(hx)))
    pd.DataFrame(rows).to_csv(OUT/"migration.csv",index=False)
    pd.DataFrame(historical).to_csv(OUT/"historical_replay.csv",index=False)


if __name__=="__main__":
    main()
