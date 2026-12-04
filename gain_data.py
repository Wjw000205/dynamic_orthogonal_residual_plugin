"""Rolling station-clock windows, retaining missing timestamps and excluding all affected windows."""
from pathlib import Path
import numpy as np
import torch

from native import sha
from oci_study import DEVICE,read
from replay_adaptive import Archive
from weather_roll_data import locked

ROOT=Path("reports_gain")
PLAN=read(ROOT/"protocol.json")
H,L=96,336


class Timeline(Archive):
    def __init__(self):
        super().__init__()
        data=ROOT/"data"
        self.series=np.load(data/"series.npy",mmap_mode="r")
        self.ticks=np.load(data/"timestamps.npy").astype("datetime64[s]").astype("int64")//600
        valid=np.load(data/"valid.npy").astype(bool)
        if not np.all(np.diff(self.ticks)==1) or self.series.shape!=(len(valid),21):
            raise ValueError("Expected a complete station clock and 21 columns")
        bad=np.r_[0,(~valid|~np.isfinite(self.series).all(1)).cumsum()]
        ids=np.arange(L,len(valid)-H+1)
        self.good=ids[bad[ids+H]==bad[ids-L]]
        self.channels=list(self.bank.meta["targets"])
        assert self.channels==list(self.bank.meta["channels"])
        self.identity.update(data={k:sha(data/k) for k in
                             ("series.npy","timestamps.npy","valid.npy","source_receipt.json")},
                             protocol=sha(ROOT/"protocol.json"),eligible=len(self.good))
        locked(ROOT/"timeline.json",self.identity)

    def take(self,start,end,n=None):
        ids=self.good[(self.ticks[self.good]>=start)&(self.ticks[self.good]+H<=end)]
        if n and len(ids)>n:
            ids=ids[np.linspace(0,len(ids)-1,n,dtype=int)]
        return ids

    def windows(self,fold):
        m=np.datetime64(fold,"M")
        a,b=[int(z.astype("datetime64[s]").astype("int64")//600) for z in (m,m+1)]
        windows=dict(fit=self.take(a-35*144,a-14*144,384),
                     legacy=self.take(a-14*144,a-7*144,256),
                     evaluation=self.take(a+int(fold=="2022-01"),b))
        if not len(windows["fit"]):
            start=a-35*144
            while len(windows["fit"])<384:
                start-=144
                if start<self.ticks[0]:
                    raise ValueError("Insufficient prior training data")
                windows["fit"]=self.take(start,a-14*144,384)
        for j in range(4):
            windows[f"p{j}"]=self.take(a-(4-j)*504,a-(3-j)*504)
        locked(ROOT/fold/"windows.json",{k:self.ticks[v].tolist() for k,v in windows.items()})
        return windows

    @torch.no_grad()
    def batch(self,o):
        x=torch.from_numpy(self.series[o[:,None]+np.arange(-L,0)]).to(DEVICE)
        y=torch.from_numpy(self.series[o[:,None]+np.arange(H)]).to(DEVICE)
        return x,self.base(x),y

    def pack(self,ids):
        if not len(ids):
            raise ValueError("Empty fit period")
        return tuple(torch.cat(parts) for parts in zip(*(self.batch(ids[i:i+32]) for i in range(0,len(ids),32))))


if __name__=="__main__":
    t=Timeline()
    for fold in PLAN["months"]:
        print(fold,{k:len(v) for k,v in t.windows(fold).items()})
