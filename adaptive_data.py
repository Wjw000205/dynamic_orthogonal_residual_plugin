"""Chronological windows on the 2021 extension, using the exact archived native predictor."""
from pathlib import Path
import numpy as np
from native import sha
from weather_roll_data import Timeline,locked,L,H,read

OUT=Path("reports_adaptive")
PLAN=read(OUT/"protocol.json")


class Extension(Timeline):
    def __init__(self):
        super().__init__()
        data=OUT/"data"
        hashes={key:sha(data/key) for key in ("series.npy","timestamps.npy","valid.npy","source_receipt.json")}
        self.series=np.load(data/"series.npy",mmap_mode="r")
        self.times=np.load(data/"timestamps.npy").astype("datetime64[s]")
        valid=np.load(data/"valid.npy").astype(bool)
        assert self.series.dtype==np.float32 and self.series.shape==(len(self.times),21)
        seconds=self.times.astype("int64")
        assert np.all(seconds%600==0) and np.all(np.diff(seconds)>0)
        self.ticks=seconds//600
        candidates=np.arange(L,len(valid)-H+1)
        invalid=np.r_[0,(~(valid&np.isfinite(self.series).all(1))).cumsum()]
        continuous=self.ticks[candidates+H-1]-self.ticks[candidates-L]==L+H-1
        self.eligible=candidates[continuous&(invalid[candidates+H]==invalid[candidates-L])]
        self.identity.update(data=hashes,eligible=len(self.eligible),protocol=sha(OUT/"protocol.json"))
        locked(OUT/"timeline.json",self.identity)

    def folds(self):
        for month in range(7,13):
            m=np.datetime64(f"2021-{month:02d}","M")
            start=m.astype("datetime64[D]")
            boundary=[start-np.timedelta64(days,"D") for days in (35,14,7,0)]
            a,b,c,_=boundary
            end=(m+1).astype("datetime64[D]")
            def take(lo,hi,n):
                o=self.indices(lo,hi)
                return o[np.linspace(0,len(o)-1,min(n,len(o)),dtype=int)]
            train=take(a,b,384)
            select=take(b,c,256)
            gate=self.indices(c,start)
            future=self.indices(max(start.astype("datetime64[m]"),np.datetime64("2021-07-01T00:10")),end)
            for earlier,later in ((train,select),(select,gate),(gate,future)):
                assert self.times[earlier[-1]+H-1]<self.times[later[0]]
            gate_start=int(c.astype("datetime64[s]").astype("int64")//600)
            locked(OUT/str(m)/"windows.json",dict(bounds=list(map(str,boundary+[end])),
                   **{k:self.ticks[v].tolist() for k,v in (("fit",train),("select",select),("gate",gate),("evaluation",future))}))
            yield str(m),train,select,gate,gate_start,future
