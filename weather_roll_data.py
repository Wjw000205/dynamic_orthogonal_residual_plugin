"""Build rolling windows exclusively from the verified Jena continuation."""
from pathlib import Path
from types import SimpleNamespace
import importlib.util
import subprocess

import numpy as np
import torch

from native import sha,write
from oci_runtime import Bank
from oci_study import DEVICE,read
from oci_net import Geometry

ROOT=Path("reports_weather_split")
PLAN=read(ROOT/"protocol.json")
METADIR=Path("reports/weather_DLinear_96")
BANK=Path("reports_oci_v2/banks/weather_DLinear_96.pt")
L,H=336,96


def locked(path,record):
    if path.exists():
        if read(path)!=record:
            raise ValueError(f"artifact inputs changed: {path}")
    else:
        write(path,record)


class Timeline:
    def __init__(self):
        meta=read(METADIR/"cache/manifest.json")
        cfg=METADIR/"resolved_configs/native.json"
        assert sha(cfg)==meta["native_config_id"] and sha(meta["checkpoint"])==meta["checkpoint_hash"]
        native=Path("vendor/DLinear")
        head=subprocess.check_output(["git","-C",str(native),"rev-parse","HEAD"],text=True).strip()
        assert head==meta["backbone_commit"]
        module_path=native/"models/DLinear.py"
        mod=importlib.util.spec_from_file_location("pinned_dlinear",module_path)
        module=importlib.util.module_from_spec(mod)
        mod.loader.exec_module(module)
        self.base=module.Model(SimpleNamespace(**read(cfg))).to(DEVICE).requires_grad_(False).eval()
        self.base.load_state_dict(torch.load(meta["checkpoint"],map_location=DEVICE,weights_only=True))
        self.bank=Bank.load(BANK).to(DEVICE)
        assert self.bank.meta["checkpoint_hash"]==meta["checkpoint_hash"]
        assert self.bank.meta["channels"]==meta["columns"] and self.bank.meta["targets"]==meta["targets"]
        cache=METADIR/"cache"
        for f in ("series.npy","fit_origins.npy","fit.npy"):
            assert sha(cache/f)==meta["files"][f]
        old_s=np.load(cache/"series.npy",mmap_mode="r")
        old_b=np.load(cache/"fit.npy",mmap_mode="r")
        ids=np.linspace(0,len(old_b)-1,64,dtype=int)
        o=np.load(cache/"fit_origins.npy")[ids]
        xs=torch.as_tensor(old_s[o[:,None]+np.arange(-L,0)],device=DEVICE)
        forecast=torch.cat([self.base(x).cpu() for x in xs.split(16)])
        err=(forecast-torch.from_numpy(old_b[ids])).abs()
        torch.testing.assert_close(forecast,torch.from_numpy(old_b[ids]),atol=2e-5,rtol=1e-5)
        d=ROOT/"data"
        self.series=np.load(d/"series.npy",mmap_mode="r")
        self.times=np.load(d/"timestamps.npy").astype("datetime64[s]")
        valid=np.load(d/"valid.npy").astype(bool)
        assert self.series.shape==(len(self.times),21) and valid.shape==(len(self.times),)
        epoch=self.times.astype("int64")
        assert (epoch%600==0).all() and (np.diff(epoch)>0).all()
        self.ticks=epoch//600
        possible=np.arange(L,len(self.series)-H+1)
        invalid=np.r_[0,(~(valid&np.isfinite(self.series).all(1))).cumsum()]
        no_missing=invalid[possible+H]==invalid[possible-L]
        continuous=self.ticks[possible+H-1]-self.ticks[possible-L]==L+H-1
        self.eligible=possible[no_missing&continuous]
        source_hashes={f:sha(d/f) for f in ("series.npy","timestamps.npy","valid.npy","source_receipt.json")}
        self.identity=dict(data=source_hashes,bank=sha(BANK),base_checkpoint=meta["checkpoint_hash"],
                           native_commit=head,code=sha(module_path),config=sha(cfg),parity_n=len(ids),
                           parity_max_abs=err.max().item(),eligible=len(self.eligible),protocol=sha(ROOT/"protocol.json"))
        locked(ROOT/"timeline.json",self.identity)

    def indices(self,start,stop,count=None):
        o=self.eligible[(self.times[self.eligible]>=start)&(self.times[self.eligible+H-1]<stop)]
        if len(o)<(count or 1):
            raise ValueError(f"insufficient complete windows for {start} - {stop}: {len(o)}")
        if count:
            o=o[np.linspace(0,len(o)-1,count,dtype=int)]
        return o

    @torch.no_grad()
    def batch(self,o):
        x=torch.from_numpy(self.series[o[:,None]+np.arange(-L,0)]).to(DEVICE)
        y=torch.from_numpy(self.series[o[:,None]+np.arange(H)]).to(DEVICE)
        b=self.base(x)
        g=self.bank(x,b)
        return x,b,y,g

    def folds(self):
        for m in range(2,7):
            month=np.datetime64(f"2021-{m:02d}","M")
            start=month.astype("datetime64[D]")
            end=(month+1).astype("datetime64[D]")
            val=start-np.timedelta64(7,"D")
            s=start-np.timedelta64(28,"D")
            fit=self.indices(s,val,384)
            sel=self.indices(val,start,256)
            test=self.indices(start,end)
            key=str(month)
            assert self.times[fit[-1]+H-1]<self.times[sel[0]] and self.times[sel[-1]+H-1]<self.times[test[0]]
            locked(ROOT/key/"windows.json",dict(fold=key,fit_start=str(s),select_start=str(val),test_start=str(start),
                 test_stop=str(end),fit_origins=self.ticks[fit].tolist(),select_origins=self.ticks[sel].tolist(),
                 eval_count=len(test),first_eval_origin=int(self.ticks[test[0]]),last_eval_origin=int(self.ticks[test[-1]]),
                 data=self.identity["data"]))
            yield key,fit,sel,test


@torch.no_grad()
def encoded(timeline,indices,anchor):
    values=[]
    for o in np.array_split(indices,range(16,len(indices),16)):
        x,b,y,g=timeline.batch(o)
        z=anchor.encoder(x,b)
        values.append((z,b,g.columns().mT@(y-b),y,g.basis,g.owner,g.state))
    return tuple(torch.cat(t) for t in zip(*values))


def unpack(pack,ix,slots):
    z,b,target,y,u,owner,state=(t[ix] for t in pack)
    return z,b,target,y,Geometry(u,owner,slots,state)
