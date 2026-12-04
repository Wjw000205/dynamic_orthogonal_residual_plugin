"""Attribute the post-warmup change to calendar periods, origins and target channels."""
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from native import sha, write
from native_oci_v2 import windows, model_path
from oci_runtime import Bank,Model
from oci_study import DEVICE
from study_oci_v2 import select_rows
from train_weather_stability import output


ROOT = Path("reports_weather_stability/epoch0")
DEST = ROOT / "periods"
MANIFEST = Path("reports/weather_DLinear_96/cache/manifest.json")
GROUP = ["seed", "split", "epoch"]


def summarize(frame):
    return dict(n=len(frame), energy=frame.energy.mean(), inner=frame.inner.mean(),
                gain=frame.gain.mean(), harm_fraction=(frame.gain < 0).mean())


def analyze(origins, channels):
    if origins.duplicated(GROUP + ["origin"]).any() or channels.duplicated(GROUP + ["channel"]).any():
        raise ValueError("duplicate record")
    for records in (origins, channels):
        np.testing.assert_allclose(records.gain, 2*records.inner-records.energy, atol=1e-7, rtol=1e-5)
    channel_metrics = channels.groupby(GROUP)[["gain","inner","energy"]].mean()
    origin_metrics = origins.groupby(GROUP)[["gain","inner","energy"]].mean()
    np.testing.assert_allclose(channel_metrics,origin_metrics.loc[channel_metrics.index],atol=1e-7,rtol=1e-5)

    # Average matched seeds by origin before describing the common window distribution.
    keys = ["split", "epoch"]
    def pooled(df, item):
        mean = df.groupby(keys+[item],as_index=False)[["gain","inner","energy"]].mean()
        return pd.concat([df,mean.assign(seed="fixed_mean")],ignore_index=True)
    origins = pooled(origins[origins.epoch>0], "origin")
    channels = pooled(channels[channels.epoch>0], "channel")
    meta = json.loads(MANIFEST.read_text(encoding="utf-8"))
    periods, tails, sensors = [], [], []
    for (seed,split,epoch), frame in origins.groupby(GROUP,sort=False):
        info = meta["splits"][split]
        start,stop = info["start"],info["stop"]
        bounds = [start+(stop-start)*i//4 for i in range(5)]
        common = dict(seed=seed,split=split,epoch=epoch)
        assert frame.origin.min() >= start and frame.origin.max()+meta["H"] <= stop
        for j,(lo,hi) in enumerate(zip(bounds,bounds[1:]),1):
            chunk = frame[(frame.origin>=lo)&(frame.origin+meta["H"]<=hi)]
            periods.append(dict(**common,period=j,raw_start=lo,raw_stop=hi,
                                nonoverlap_capacity=(hi-lo)//meta["H"],**summarize(chunk)))
        gains = frame.sort_values(["gain","origin"]).gain.to_numpy()
        negatives = -np.minimum(gains,0.).sum()
        for tail in (.01,.05,.10):
            n=math.ceil(tail*len(gains))
            tails.append(dict(**common,**summarize(frame),tail=tail,removed=n,
                              remaining_gain=gains[n:].mean(),median_gain=np.median(gains),
                              hurt_mass_share=-np.minimum(gains[:n],0.).sum()/negatives if negatives else np.nan))

    for (seed,split,epoch),frame in channels.groupby(GROUP,sort=False):
        ranked=frame.sort_values(["gain","channel"])
        negatives = -np.minimum(ranked.gain,0.).sum()
        names = [str(ch) for ch in ranked.channel.iloc[:3]]
        sensors.append(dict(seed=seed,split=split,epoch=epoch,**summarize(frame),
                            hurt_channels=int((frame.gain<0).sum()),worst3=" | ".join(names),
                            worst3_hurt_mass_share=-np.minimum(ranked.gain.iloc[:3],0.).sum()/negatives if negatives else np.nan,
                            remove_worst3_gain=ranked.gain.iloc[3:].mean()))
    return pd.DataFrame(periods),pd.DataFrame(tails),pd.DataFrame(sensors)


@torch.inference_mode()
def route_probe(updates):
    """How well does the residual coefficient bias estimated on fit transfer by route?"""
    meta=json.loads(MANIFEST.read_text(encoding="utf-8"))
    bank=Bank.load("reports_oci_v2/banks/weather_DLinear_96.pt").to(DEVICE)
    samples={s:windows(MANIFEST.parent,meta,s,n,bank) for s,n in (("fit",384),("select",256))}
    inputs={s:sample[0] for s,sample in samples.items()}
    route_ids=pd.concat([pd.DataFrame(dict(split=s,origin=ids.cpu().numpy(),state=d[3].state.cpu().numpy()))
                         for s,(d,ids) in samples.items()],ignore_index=True)
    tagged=updates.merge(route_ids,on=["split","origin"],how="left",validate="many_to_one")
    assert tagged.state.notna().all()
    actual=tagged.groupby(GROUP+["state"]).agg(n=("gain","size"),gain=("gain","mean"),energy=("energy","mean"),
                                                    inner=("inner","mean")).reset_index()
    actual.to_csv(DEST/"updates_by_route.csv",index=False)
    comparisons=[]
    for (seed,epoch),grp in actual.groupby(["seed","epoch"]):
        fit=grp[grp.split=="fit"].set_index("state").sort_index()
        select=grp[grp.split=="select"].set_index("state").sort_index()
        if not fit.index.equals(select.index):
            raise ValueError("route reweighting needs comparable states")
        pf,ps=fit.n/fit.n.sum(),select.n/select.n.sum()
        gm=(ps*select.gain).sum()
        gf=(pf*fit.gain).sum()
        gs_fit_mix=(pf*select.gain).sum()
        comparisons.append(dict(seed=seed,epoch=epoch,fit_gain=gf,select_gain=gm,
                                select_gain_fit_weights=gs_fit_mix,
                                changed_state_gains_at_fit_weights=gs_fit_mix-gf,
                                changed_mix_at_select_state_gains=gm-gs_fit_mix))
    pd.DataFrame(comparisons).to_csv(DEST/"route_reweighting.csv",index=False)
    route_rows=[]
    for seed in (2027,2028,2029):
        path=model_path("weather_DLinear_96",seed,"initial") if seed==2027 else output(seed)/"initial.pt"
        anchor=Model.load(path).to(DEVICE).eval()
        anchor.enabled.fill_(True)
        error={}
        routes={}
        for s,d in inputs.items():
            parts=[]
            for ix in torch.arange(len(d[0]),device=DEVICE).split(16):
                x,b,y,g=select_rows(d,ix)
                a0=anchor(x,b,g,"coefficients")
                err=g.columns().double().mT@(y.double()-b.double())-a0.double()
                parts.append(err)
            error[s]=torch.cat(parts)
            routes[s]=d[3].state
        for j in sorted(set(routes["fit"].tolist())|set(routes["select"].tolist())):
            a=error["fit"][routes["fit"]==j]
            b=error["select"][routes["select"]==j]
            # Unobserved states emit the zero update.
            bias=a.mean(0) if len(a) else torch.zeros_like(error["fit"][0])
            norm=bias.square().sum()/(meta["H"]*len(meta["targets"]))
            for s,z in (("fit",a),("select",b)):
                if not len(z):
                    continue
                dot=(z*bias).sum((1,2)).mean()/(meta["H"]*len(meta["targets"]))
                dist=(z.square().sum((1,2))).mean()/(meta["H"]*len(meta["targets"]))
                route_rows.append(dict(seed=seed,split=s,state=j,n=len(z),n_fit=len(a),
                                  gain=(2*dot-norm).item(),inner=dot.item(),energy=norm.item(),
                                  anchor_observed_coef_mse=dist.item(),anchor=sha(path)))
    frame=pd.DataFrame(route_rows)
    frame.to_csv(DEST/"fit_route_bias.csv",index=False)
    return frame

if __name__=="__main__":
    orig,chan = ROOT/"origins.csv.gz",ROOT/"channels.csv"
    updates=pd.read_csv(orig)
    outputs=analyze(updates,pd.read_csv(chan))
    DEST.mkdir(parents=True,exist_ok=True)
    for table,name in zip(outputs,("calendar_periods","origin_tails","channel_concentration")):
        table.to_csv(DEST/(name+".csv"),index=False)
    route_probe(updates)
    write(DEST/"receipt.json",dict(code=sha(__file__),origins=sha(orig),channels=sha(chan),manifest=sha(MANIFEST),
                                  epochs=[1,2,3,4,5,6],split_ids=["fit","select"],
                                  periods="four equal-duration subperiods within each original raw split; exclude windows straddling boundaries",
                                  tails="post-hoc rank harmful origin contributions within each split; fixed_mean averages seeds first",
                                  channel_normalization="mean per target channel; simple channel mean equals overall gain"))
