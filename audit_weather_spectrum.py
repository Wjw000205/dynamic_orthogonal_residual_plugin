"""Post-hoc spectral energy of observed residuals and the frozen two-head forecast."""
import numpy as np
import pandas as pd
import torch

from audit_split_partitions import ROOT,OUT,PLAN,build,partition,geometry,folds
from native import sha,write
from oci_runtime import Model
from oci_study import DEVICE,read
from orthogonal_bands import cosine_basis,low_moments,orthogonal_band_extension
from replay_adaptive import Archive
from train_weather_split import anchor_path

DEST = OUT/"frequency"
BANDS = [(0,1),(1,4),(4,8),(8,16),(16,32),(32,96)]
FIELDS = ["base","corrected","gain","prediction_energy","projected_residual","outside_residual","cross"]


def summary(rows,keys):
    weighted = rows.assign(**{k:rows.n*rows[k] for k in FIELDS})
    sums = weighted.groupby(keys)[FIELDS+["n"]].sum()
    sums[FIELDS] = sums[FIELDS].div(sums.n,axis=0)
    return sums.reset_index()


@torch.inference_mode()
def main():
    DEST.mkdir(exist_ok=True)
    t = Archive()
    table = partition(t.bank,"level")
    lock = read(ROOT/"partition_lock.json")
    d = cosine_basis(96,device=DEVICE)
    groups = low_moments(96,8,device=DEVICE)
    # Compare two complete frames, plus a strict higher-band extension compatible with U.
    moment = torch.cat(list(groups.values()),1)
    torch.testing.assert_close(moment.mT@moment,torch.eye(96,device=DEVICE,dtype=d.dtype))
    ranges = [(str(a) if b==a+1 else f"{a}-{b-1}",a,b) for a,b in BANDS]
    start = 96
    for name,q in groups.items():
        ranges.append((name,start,start+q.size(1)))
        start += q.size(1)
    basis = torch.cat((d,moment),1)
    extensions,details = [],[]
    for s,owners in enumerate(t.bank.owner):
        u = t.bank.union[s,:,owners>=0].double()
        v = orthogonal_band_extension(u,d[:,8:])
        assert torch.allclose(u.mT@v,torch.zeros_like(u.mT@v),atol=2e-10,rtol=0)
        extensions.append(v@v.mT)
        details.append(dict(state=s,rank=u.size(1),pure_higher_extra_rank=v.size(1),
                       basis_higher_share=float((d[:,8:].mT@u).square().sum()/u.size(1)) if u.size(1) else None))
    extensions = torch.stack(extensions)
    rows,extra = [],[]
    max_error = 0.
    ref = pd.read_csv(ROOT/"partition_monthly.csv").query("arm=='level_tcn'").set_index(["fold","seed"])
    for fold in folds():
        ids = t.indices(fold,"evaluation")
        for seed in PLAN["seeds"]:
            anchor = Model.load(anchor_path(seed)).to(DEVICE)
            path = ROOT/"partitions"/fold/str(seed)/"level_tcn.pt"
            assert sha(path)==lock[path.as_posix()]
            net = build("level_tcn",seed).eval()
            net.load_state_dict(torch.load(path,map_location=DEVICE,weights_only=True)["pair"])
            values,ext = [],[]
            for i in range(0,len(ids),32):
                x,b,y,g = t.batch(ids[i:i+32])
                geo = geometry(table,g.state)
                delta = geo.columns().double()@net(anchor.encoder(x,b),geo).double()
                e = y.double()-b
                u = g.columns().double()
                inside = u@(u.mT@e)
                a,p,c = [basis.mT@v for v in (e,delta,inside)]
                sse = torch.stack([a*a,(a-p).square(),(2*a-p)*p,p*p,c*c,(a-c).square(),2*c*(a-c)],-1)
                values.append(sse.sum(0))
                ext.append((extensions[g.state]@e).square().sum((0,1)))
                err = (moment@a[:,96:]-e).abs().max().item()
                max_error = max(max_error,err)
            values = (torch.stack(values).sum(0)/(len(ids)*96)).cpu().numpy()
            ext = (torch.stack(ext).sum(0)/(len(ids)*96)).cpu().numpy()
            channels = anchor.spec.targets
            rain = channels.index("rain (mm)")
            np.testing.assert_allclose(values[:96,:,1].sum(0).mean(),ref.loc[(fold,seed),"mse"],atol=2e-6)
            np.testing.assert_allclose(values[:96].sum(0),values[96:].sum(0),atol=1e-11)
            np.testing.assert_allclose(values[...,0],values[...,4:].sum(-1),atol=1e-11)
            for scope,mask in [("all",np.ones(len(channels),bool)),("without_rain",np.arange(len(channels))!=rain),
                               ("rain_only",np.arange(len(channels))==rain)]:
                base = dict(fold=fold,seed=seed,scope=scope,n=len(ids))
                for band,a,b in ranges:
                    rows.append(dict(**base,frame="dct" if a<96 else "moments",band=band,
                                     **dict(zip(FIELDS,values[a:b,mask].sum(0).mean(0)))))
                extra.append(dict(**base,pure_extension_observed_energy=ext[mask].mean()))
            print(fold,seed,flush=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(DEST/"spectrum_month_seed.csv",index=False)
    summary(frame,["scope","frame","band"]).to_csv(DEST/"spectrum.csv",index=False)
    pd.DataFrame(extra).to_csv(DEST/"pure_extension_energy.csv",index=False)
    write(DEST/"spectrum_check.json",dict(source=sha(__file__),basis=sha("orthogonal_bands.py"),
          parent=sha(ROOT/"partition_lock.json"),max_reconstruction_error=max_error,states=details))


if __name__=="__main__":
    main()
