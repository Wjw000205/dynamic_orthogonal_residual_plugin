"""Fresh fits for the variable-K study and independent comparison with archived tensors."""
import argparse
import time

import numpy as np
import torch
from threadpoolctl import threadpool_limits

import cross_heads as heads
from component_v06 import atomic_save
from cross_study import evidence
from k_data import Data, TASKS, SEEDS, DEVICE, archive, REFERENCE
from native import sha,write
from oci_study import read
from train_gain import verify
from weather_roll_data import locked

CODE=("k_data.py","train_k.py","cross_study.py","cross_geometry.py","cross_heads.py","gain_heads.py",
      "orthogonal_bands.py","gain_policy.py","soft_policy.py","online_data.py","gain_data.py","replay_adaptive.py")


def tensors(path):
    return torch.load(path,map_location="cpu",weights_only=True)


def difference(actual,prior):
    if isinstance(prior,dict):
        return max((difference(actual[k],v) for k,v in prior.items() if isinstance(v,(dict,torch.Tensor))),default=0.)
    if actual.shape!=prior.shape or actual.dtype!=prior.dtype:
        raise ValueError("Incompatible reference tensor")
    result=float((actual-prior).abs().max())
    if not np.isfinite(result):
        raise ValueError("Invalid parameter")
    return result


def parity(old,seed,bundle,current):
    sub=old/str(seed)
    with np.load(sub/"calibration.npz",allow_pickle=False) as previous:
        np.testing.assert_array_equal(current["support"][:4],previous["support"][:4])
        matrix=max(float(np.max(np.abs(v[:4]-previous[k][:4]))) for k,v in current.items())
    if not np.isfinite(matrix):
        raise ValueError("Nonfinite evidence")
    return dict(ridge_max_abs=difference(bundle,tensors(old/"ridge.pt")),
                neural_max_abs=difference(bundle,tensors(sub/"heads.pt")),calibration_max_abs=matrix)


def train(task):
    d=Data(task)
    path=d.root/"native.json"
    locked(path,d.meta)
    files={**d.files,**{p:sha(p) for p in CODE},path.as_posix():sha(path)}
    common=dict(task=task,base=d.binding,files=files.copy())
    for f,w in d.blocks.items():
        folder=d.root/f
        old=archive(task,f)
        win=folder/"windows.json"
        locked(win,w)
        ridge=folder/"ridge.pt"
        pack=None
        for seed in SEEDS:
            dest=folder/str(seed)
            dest.mkdir(parents=True,exist_ok=True)
            neural,cal,receipt=[dest/k for k in ("heads.pt","calibration.npz","fit.json")]
            refs=[old/"windows.json",old/"ridge.pt",old/str(seed)/"heads.pt",old/str(seed)/"calibration.npz"]
            original=read(refs[0])
            if any(w[k]!=original[k] for k in ("fit","p0","p1","p2","p3")):
                raise ValueError("Archive calendar mismatch")
            ident=dict(common=common,fold=f,seed=seed,window=sha(win),archive={p.as_posix():sha(p) for p in refs})
            if not receipt.exists():
                if pack is None:
                    pack=d.pack(w["fit"])
                result,stats=heads.fit(*pack,seed)
                head={k:result.pop(k) for k in ("mlp","tcn")}
                if ridge.exists():
                    if difference(result,tensors(ridge))!=0:
                        raise ValueError("Seed-dependent shared ridge")
                else:
                    atomic_save(ridge,result)
                atomic_save(neural,head)
                bundle={**result,**head}
                start=time.perf_counter()
                current=evidence(d,w,heads.load(bundle,DEVICE))
                seconds=time.perf_counter()-start
                np.savez_compressed(cal,**current)
                # The trained model and observed calibration evidence are finalized
                # before the archived weights or moments are read for audit.
                errors=parity(old,seed,bundle,current)
                write(receipt,dict(identity=ident,task=task,fold=f,seed=seed,base=d.binding,stats=stats,
                    heads_sha=sha(neural),ridge_sha=sha(ridge),matrix_sha=sha(cal),parity=errors,
                    support=current["support"][:4].tolist(),calibration_seconds=seconds))
            r=read(receipt)
            if (r["identity"]!=ident or r["heads_sha"]!=sha(neural)
                    or r["ridge_sha"]!=sha(ridge) or r["matrix_sha"]!=sha(cal)):
                raise ValueError("Changed fit artifact "+str(receipt))
            for p in (win,ridge,neural,cal,receipt,*refs):
                files[p.as_posix()]=sha(p)
        print(task,f,"max abs",max(r["parity"].values()),flush=True)
    lock=d.root/"training_lock.json"
    locked(lock,dict(task=task,folds=d.folds,seeds=SEEDS,files=files))
    verify(lock)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tasks",nargs="+",choices=TASKS)
    torch.set_num_threads(1)
    with threadpool_limits(limits=1,user_api="blas"):
        for task in parser.parse_args().tasks:
            train(task)
