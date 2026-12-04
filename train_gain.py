"""Fit all candidate maps and lock their identities before learning partitions."""
from pathlib import Path
import torch

from component_v06 import atomic_save
from gain_data import ROOT,PLAN,Timeline
import gain_heads
from native import sha,write
from oci_study import read
from weather_roll_data import locked


def verify(path):
    record=read(path)
    for p,d in record["files"].items():
        if sha(p)!=d:
            raise ValueError(f"Changed locked input {p}")
    return record


def main():
    t=Timeline()
    code={p:sha(p) for p in ["train_gain.py","gain_heads.py","gain_data.py","orthogonal_bands.py"]}
    files=dict(code)
    for p in [ROOT/"protocol.json",ROOT/"timeline.json"]:
        files[p.as_posix()]=sha(p)
    for fold in PLAN["months"]:
        root=ROOT/fold
        windows=t.windows(fold)
        train=t.pack(windows["fit"])
        shared=root/"ridge.pt"
        for seed in PLAN["seeds"]:
            dest=root/str(seed)
            dest.mkdir(parents=True,exist_ok=True)
            path=dest/"heads.pt"
            receipt=dest/"fit.json"
            ident=dict(fold=fold,seed=seed,code=code,windows=sha(root/"windows.json"),timeline=sha(ROOT/"timeline.json"))
            if receipt.exists():
                r=read(receipt)
                if r["inputs"]!=ident or sha(shared)!=r["ridge_sha"] or sha(path)!=r["heads_sha"]:
                    raise ValueError(f"Cannot reuse {receipt}")
            else:
                bundle,stats=gain_heads.fit(*train,seed)
                heads={k:bundle.pop(k) for k in ("mlp","tcn")}
                if shared.exists():
                    existing=torch.load(shared,map_location="cpu",weights_only=True)
                    for k in ("center","scale","intercept","ridge"):
                        torch.testing.assert_close(existing[k],bundle[k],atol=0,rtol=0)
                else:
                    atomic_save(shared,bundle)
                atomic_save(path,heads)
                write(receipt,dict(inputs=ident,stats=stats,ridge_sha=sha(shared),heads_sha=sha(path)))
            for p in (path,receipt,shared,root/"windows.json"):
                files[p.as_posix()]=sha(p)
        print(fold,"fit complete",flush=True)
    locked(ROOT/"training_lock.json",dict(files=files))


if __name__=="__main__":
    main()
