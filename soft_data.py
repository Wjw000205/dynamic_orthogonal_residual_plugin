"""Chronological 2023 continuation. Only the data files and first evaluation tick change."""
import numpy as np
from pathlib import Path

from gain_data import Timeline as Previous
from replay_adaptive import Archive
from native import sha
from oci_study import read
from weather_roll_data import locked

ROOT=Path("reports_soft")
OLD=Path("reports_gain")
PLAN=read(ROOT/"protocol.json")


class Timeline(Previous):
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
        assert self.channels==list(self.bank.meta["channels"])
        self.identity.update(data={k:sha(d/k) for k in ("series.npy","timestamps.npy","valid.npy","source_receipt.json")},
                             protocol=sha(ROOT/"protocol.json"),eligible=len(self.good))
        locked(ROOT/"timeline.json",self.identity)

    def windows(self,fold):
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
                     evaluation=self.take(a+int(fold=="2023-01"),b))
        for j in range(4):
            windows[f"p{j}"]=self.take(a-(4-j)*504,a-(3-j)*504)
        record={k:self.ticks[v].tolist() for k,v in windows.items()}
        if fold in PLAN["warm"]:
            previous=read(OLD/fold/"windows.json")
            if any(record[k]!=previous[k] for k in record if k!="evaluation"):
                raise ValueError("Historical calibration origins changed")
        locked(ROOT/fold/"windows.json",record)
        return windows


if __name__=="__main__":
    t=Timeline()
    for f in PLAN["warm"]+PLAN["months"]:
        print(f,{k:len(v) for k,v in t.windows(f).items()})
