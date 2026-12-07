"""Fit and lock task-specific experts. Native forecasts are prepared by cross_ett/cross_weather."""
import argparse
import gzip
import json
from pathlib import Path
import time

import numpy as np
import torch
from threadpoolctl import threadpool_limits

import cross_heads as heads
from cal_runtime import Maps
from component_v06 import atomic_save
from fit_calibration import matrix
from gain_runtime import bundle_from, read_plans
from native import sha, write
from oci_study import DEVICE, read
from online_policy import CONFIG, H
from orthogonal_bands import cosine_basis
from select_online import calibrate
from soft_policy import FIELDS, statistics, support
from train_gain import verify
from weather_roll_data import locked

ROOT=Path("reports_cross")
PLAN=read(ROOT/"protocol.json")
L=336
TASKS=PLAN["tasks"]
SEEDS=PLAN["seeds"]
SOURCES=["cross_study.py","cross_heads.py","gain_heads.py","orthogonal_bands.py","select_online.py",
         "soft_policy.py","cal_policy.py","gain_policy.py","online_policy.py","reports_cross/protocol.json",
         "reports_cal/attenuation.json","reports_online/protocol.json"]


class Data:
    def __init__(self,task):
        if task not in TASKS:
            raise ValueError(task)
        self.task=task
        self.root=ROOT/task
        self.root.mkdir(parents=True,exist_ok=True)
        cache=ROOT/"cache"/task
        if cache.is_dir():
            paths=[cache/(k+".npy") for k in ("series","base","ticks")]
            self.x,self.b,self.ticks=[np.load(p,mmap_mode="r") for p in paths]
            paths.append(cache/"meta.json")
            self.meta=read(paths[-1])
        else:
            paths=[cache.with_suffix(".npz")]
            with np.load(paths[0],allow_pickle=False) as d:
                self.x,self.b,self.ticks=[d[k] for k in ("series","base","ticks")]
                self.meta=json.loads(str(d["meta"].item()))
        self.channels=self.meta["channels"]
        self.c=len(self.channels)
        if (len(set(self.channels))!=self.c or not np.all(np.diff(self.ticks)==1)
                or self.x.shape!=(len(self.ticks),self.c) or self.b.shape!=(len(self.ticks),H,self.c)):
            raise ValueError("Unexpected schema or clock")
        self.files={p.as_posix():sha(p) for p in paths}
        self.binding=sha(paths[-1])
        self.weather=task.startswith("weather")
        self.blocks=self.weather_blocks() if self.weather else self.ett_blocks()
        self.folds=[f for f,w in self.blocks.items() if w["evaluation"]]
        for fold,w in self.blocks.items():
            self.check(w)
            locked(self.root/fold/"windows.json",w)

    def weather_blocks(self):
        out={}
        p=read("reports_online/protocol.json")
        for f in p["warm"]+p["months"]:
            warm=f in p["warm"]
            src=Path("reports_cal" if warm else "reports_online")/f/"windows.json"
            self.files[src.as_posix()]=sha(src)
            w=read(src)
            m=np.datetime64(f,"M")
            start,end=[int(t.astype("datetime64[s]").astype("int64")//600) for t in (m,m+1)]
            out[f]=dict(w,start=start,end=end,evaluation=[] if warm else w["evaluation"])
        return out

    def ett_blocks(self):
        a=int(self.meta["test_end"])
        edges=np.linspace(a,int(self.ticks[-1])+1,5,dtype=int)
        if not np.all(np.diff(edges)==755):
            raise ValueError("Unexpected ETTh1 tail")
        out={}
        for j,(start,end) in enumerate(zip([a-1440,a-720,*edges[:-1]],[a-720,a,*edges[1:]])):
            start,end=int(start),int(end)
            left=start-768
            fit=np.arange(left-480,left-H+1)
            fit=fit[np.linspace(0,len(fit)-1,384,dtype=int)]
            w=dict(start=start,end=end,fit=fit.tolist(),evaluation=list(range(start,end-H+1)) if j>=2 else [])
            for k in range(4):
                w[f"p{k}"]=list(range(left+k*192,left+(k+1)*192-H+1))
            out[f"block{j-1:02}" if j>=2 else f"warm{j+1}"]=w
        return out

    def check(self,w):
        spans=[w[k] for k in ("fit","p0","p1","p2","p3","evaluation") if w[k]]
        if (len(w["fit"])!=384 or min(w["fit"])<self.meta["first_allowed"]
                or any(max(a)+H>min(b) for a,b in zip(spans,spans[1:]))
                or max(max(w[f"p{k}"],default=-10**12) for k in range(4))+H>w["start"]):
            raise ValueError("Invalid chronology")
        if w["evaluation"] and (min(w["evaluation"])<w["start"] or max(w["evaluation"])+H>w["end"]):
            raise ValueError("Evaluation crosses a block boundary")
        bad=np.r_[0,(~np.isfinite(self.x).all(1)).cumsum()]
        for ticks in spans:
            ix=np.asarray(ticks)-self.ticks[0]
            if (np.any(np.diff(ix)<=0) or min(ix)<L or max(ix)+H>len(self.x)
                    or np.any(bad[ix+H]!=bad[ix-L]) or not np.isfinite(self.b[ix]).all()):
                raise ValueError("Unavailable native window")

    def batch(self,ticks):
        ix=np.asarray(ticks)-self.ticks[0]
        return tuple(torch.as_tensor(a,device=DEVICE,dtype=torch.float32) for a in
                     (self.x[ix[:,None]+np.arange(-L,0)],self.b[ix],self.x[ix[:,None]+np.arange(H)]))


@torch.inference_mode()
def evidence(data,w,experts):
    u=cosine_basis(H,device=DEVICE)
    shapes=[(data.c,7,8,8),(data.c,7,88)]*2
    # The legacy fifth slot is unused by all retained policies.
    result={k:np.zeros((5,*shape)) for k,shape in zip(FIELDS,shapes)}
    result["support"]=np.zeros(5,dtype=int)
    for j in range(4):
        ids=w[f"p{j}"]
        result["support"][j]=support(np.asarray(ids))
        for i in range(0,len(ids),48):
            x,b,y=data.batch(ids[i:i+48])
            a=(y.double()-b).mT@u
            for k,v in zip(FIELDS,statistics(a,experts(x,b))):
                result[k][j]+=v.cpu().numpy()*len(x)/len(ids)
    return result


def train(task):
    torch.set_num_threads(1)
    data=Data(task)
    verify(Path("reports_cal/calibrator_lock.json"))
    models=read("reports_cal/attenuation.json")["models"]
    files={**data.files,**{k:sha(k) for k in SOURCES}}
    source="cross_weather.py" if data.weather else "cross_ett.py"
    files[source]=sha(source)
    identity=data.root/"native.json"
    locked(identity,data.meta)
    files[identity.as_posix()]=sha(identity)
    inputs=dict(files=files.copy(),version=PLAN["version"])
    history=[]
    for f,w in data.blocks.items():
        folder=data.root/f
        window=folder/"windows.json"
        ridge=folder/"ridge.pt"
        pack=None
        for seed in SEEDS:
            dest=folder/str(seed)
            dest.mkdir(parents=True,exist_ok=True)
            path,weights,stats,matrix_path=[dest/k for k in ("plans.json.gz","heads.pt","fit.json","calibration.npz")]
            past=[data.root/h/str(seed)/"calibration.npz" for h in reversed(history[-3:])]
            ident=dict(inputs=inputs,window=sha(window),seed=seed,prior={p.as_posix():sha(p) for p in past})
            if not stats.exists():
                if pack is None:
                    pack=data.batch(w["fit"])
                bundle,receipt=heads.fit(*pack,seed)
                neural={k:bundle.pop(k) for k in ("mlp","tcn")}
                if ridge.exists():
                    old=torch.load(ridge,map_location="cpu",weights_only=True)
                    for k in ("center","scale","intercept","ridge"):
                        torch.testing.assert_close(old[k],bundle[k],rtol=0,atol=0)
                else:
                    atomic_save(ridge,bundle)
                atomic_save(weights,neural)
                start=time.perf_counter()
                expert=heads.load(dict(bundle,**neural),DEVICE)
                current=evidence(data,w,expert)
                np.savez_compressed(matrix_path,**current)
                if f in data.folds:
                    plans=calibrate(current,[matrix(p) for p in past],models)
                    Maps(plans,"cpu")
                    manifest=dict(version=PLAN["version"],task=task,fold=f,seed=seed,history=L,channels=data.channels,
                        actions=list(heads.NAMES),online_config=CONFIG,start=w["start"],end=w["end"],
                        base=data.binding,heads_sha=sha(weights),ridge_sha=sha(ridge),plans=plans)
                    path.write_bytes(gzip.compress(json.dumps(manifest,allow_nan=False).encode(),mtime=0))
                write(stats,dict(identity=ident,stats=receipt,heads=sha(weights),ridge=sha(ridge),matrix=sha(matrix_path),
                     plans=sha(path) if f in data.folds else None,support=current["support"][:4].tolist(),
                     selection_seconds=time.perf_counter()-start))
            r=read(stats)
            if (r["identity"]!=ident or r["heads"]!=sha(weights) or r["ridge"]!=sha(ridge)
                    or r["matrix"]!=sha(matrix_path) or r["plans"]!=(sha(path) if f in data.folds else None)):
                raise ValueError("Changed fit receipt "+str(stats))
            for p in [window,weights,ridge,stats,matrix_path]+([path] if f in data.folds else []):
                files[p.as_posix()]=sha(p)
        history.append(f)
        print(task,f,"locked",flush=True)
    locked(data.root/"policy_lock.json",dict(files=files,folds=data.folds))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tasks",nargs="+",choices=TASKS)
    with threadpool_limits(limits=1,user_api="blas"):
        for task in parser.parse_args().tasks:
            train(task)
