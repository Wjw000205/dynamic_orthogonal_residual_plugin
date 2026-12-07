"""Original task clocks and labelled windows for fresh variable-rank plugin fits."""
from pathlib import Path

import numpy as np
import torch

from cross_geometry import ALL,REFERENCE,directory
from cross_study import Data as CrossData, SEEDS, L, H, DEVICE
from native import sha
from oci_study import read
from online_data import Timeline

ROOT=Path("reports_k")
TASKS=list(ALL)


def archive(task,fold):
    if task==REFERENCE and fold.startswith("2024-"):
        return Path("reports_cal")/fold
    return directory(task)/fold


class Data:
    """Public indices are first target ticks, including for native Weather DLinear."""
    def __init__(self,task):
        if task not in TASKS:
            raise ValueError(task)
        self.task,self.root=task,ROOT/task
        self.weather=task.startswith("weather")
        if task!=REFERENCE:
            d=self.source=CrossData(task)
            self.channels,self.blocks,self.folds=d.channels,d.blocks,d.folds
            self.files,self.meta,self.binding=dict(d.files),d.meta,d.binding
        else:
            d=self.source=Timeline()
            plan=read("reports_online/protocol.json")
            self.channels,self.folds=list(d.channels),plan["months"]
            self.binding=d.identity["base_checkpoint"]
            self.meta=dict(channels=self.channels,identity=d.identity)
            paths=[Path("reports_online/timeline.json"),Path("reports_online/protocol.json"),
                   Path("reports_adaptive/data/dlinear.pth")]
            paths.extend(Path("reports_online/data")/k for k in d.identity["data"])
            self.blocks={}
            for f in plan["warm"]+self.folds:
                path=archive(task,f)/"windows.json"
                paths.append(path)
                m=np.datetime64(f,"M")
                start,end=[int(t.astype("datetime64[s]").astype("int64")//600) for t in (m,m+1)]
                w=read(path)
                if f in self.folds and not all(np.array_equal(d.ticks[ix],w[k]) for k,ix in d.windows(f).items()):
                    raise ValueError("Changed DLinear windows")
                self.blocks[f]=dict(w,start=start,end=end,evaluation=w["evaluation"] if f in self.folds else [])
            self.files={p.as_posix():sha(p) for p in paths}
        self.c=len(self.channels)
        self.ticks=d.ticks
        for f,w in self.blocks.items():
            spans=[w[k] for k in ("fit","p0","p1","p2","p3","evaluation") if w[k]]
            if (len(w["fit"])!=384 or any(max(a)+H>min(b) for a,b in zip(spans,spans[1:]))
                or max(max(w[f"p{k}"],default=-10**12) for k in range(4))+H>w["start"]
                or (w["evaluation"] and (min(w["evaluation"])<w["start"] or max(w["evaluation"])+H>w["end"]))):
                raise ValueError("Unexpected labels in "+f)

    def batch(self,ticks):
        if self.task!=REFERENCE:
            return self.source.batch(ticks)
        ix=np.searchsorted(self.ticks,ticks)
        np.testing.assert_array_equal(self.ticks[ix],ticks)
        return self.source.batch(ix)

    def pack(self,ticks):
        if self.task==REFERENCE:
            # Preserve the native batching of the original DLinear train pass.
            return tuple(torch.cat(parts) for parts in zip(*(self.batch(ticks[i:i+32]) for i in range(0,len(ticks),32))))
        return self.batch(ticks)
