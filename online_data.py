"""2025 rolling windows with the same DLinear, native scale and calendar rules as v3."""
from pathlib import Path

import numpy as np

from gain_data import Timeline as WindowOps
from native import sha
from oci_study import read
from replay_adaptive import Archive
from weather_roll_data import locked

ROOT=Path("reports_online")
DEV=Path("reports_cal")
PLAN=read(ROOT/"protocol.json")


class Timeline(WindowOps):
    def __init__(self):
        Archive.__init__(self)
        d=ROOT/"data"
        self.series=np.load(d/"series.npy",mmap_mode="r")
        stamps=np.load(d/"timestamps.npy").astype("datetime64[s]").astype("int64")
        valid=np.load(d/"valid.npy").astype(bool)
        self.ticks=stamps//600
        if np.any(stamps%600) or np.any(np.diff(self.ticks)!=1) or self.series.shape!=(len(valid),21):
            raise ValueError("Invalid station timeline")
        bad=np.r_[0,(~valid|~np.isfinite(self.series).all(1)).cumsum()]
        ids=np.arange(336,len(valid)-96+1)
        self.good=ids[bad[ids+96]==bad[ids-336]]
        self.channels=list(self.bank.meta["targets"])
        receipt=read(d/"source_receipt.json")
        if (self.channels!=list(self.bank.meta["channels"]) or
                self.channels!=list(receipt["official_to_native_columns"].values())):
            raise ValueError("Channel order differs from the archived station schema")
        self.identity.update(data={k:sha(d/k) for k in ("series.npy","timestamps.npy","valid.npy","source_receipt.json")},
                             protocol=sha(ROOT/"protocol.json"),eligible=len(self.good))
        for name,digest in receipt["files"].items():
            if self.identity["data"][name]!=digest:
                raise ValueError(f"Station array differs from source receipt: {name}")
        locked(ROOT/"timeline.json",self.identity)

    def windows(self,fold):
        if fold not in PLAN["months"]:
            raise ValueError("Outside the locked evaluation calendar")
        m=np.datetime64(fold,"M")
        a,b=[int(v.astype("datetime64[s]").astype("int64")//600) for v in (m,m+1)]
        start=a-35*144
        fit=self.take(start,a-14*144,384)
        if not len(fit):
            while len(fit)<384:
                start-=144
                if start<self.ticks[0]:
                    raise ValueError("Insufficient earlier fit data")
                fit=self.take(start,a-14*144,384)
        windows=dict(fit=fit,legacy=self.take(a-14*144,a-7*144,256),
                     evaluation=self.take(a+int(fold=="2025-01"),b))
        for j in range(4):
            windows[f"p{j}"]=self.take(a-(4-j)*504,a-(3-j)*504)
        for first,second in zip(("fit","p0","p1","p2","p3"),("p0","p1","p2","p3","evaluation")):
            x,y=windows[first],windows[second]
            if len(x) and len(y) and x[-1]+96>y[0]:
                raise ValueError("Overlapping label spans")
        locked(ROOT/fold/"windows.json",{k:self.ticks[v].tolist() for k,v in windows.items()})
        return windows


if __name__=="__main__":
    t=Timeline()
    for f in PLAN["months"]:
        print(f,{k:len(v) for k,v in t.windows(f).items()})
