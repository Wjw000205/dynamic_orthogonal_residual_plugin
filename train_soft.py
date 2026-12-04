"""Refit the preserved v1 expert pool. No policy tuning or evaluation labels."""
import torch

import gain_heads
from component_v06 import atomic_save
from native import sha,write
from oci_study import read
from soft_data import Timeline,PLAN,ROOT,OLD
from weather_roll_data import locked


def main():
    t=Timeline()
    code={p:sha(p) for p in ("train_soft.py","soft_data.py","gain_data.py","gain_heads.py","orthogonal_bands.py")}
    files=dict(code)
    for path in (ROOT/"protocol.json",ROOT/"timeline.json"):
        files[path.as_posix()]=sha(path)
    old_lock=read(OLD/"training_lock.json")["files"]
    for f in PLAN["warm"]+PLAN["months"]:
        folder=ROOT/f
        windows=t.windows(f)
        warm=f in PLAN["warm"]
        base=OLD/f if warm else folder
        shared=base/"ridge.pt"
        window_sha=sha(folder/"windows.json")
        files[(folder/"windows.json").as_posix()]=window_sha
        train=None
        for seed in PLAN["seeds"]:
            dest=base/str(seed)
            model,receipt=dest/"heads.pt",dest/"fit.json"
            ident=dict(fold=f,seed=seed,code=code,windows=window_sha,timeline=sha(ROOT/"timeline.json"))
            if not warm and not receipt.exists():
                dest.mkdir(parents=True,exist_ok=True)
                if train is None:
                    train=t.pack(windows["fit"])
                bundle,stats=gain_heads.fit(*train,seed)
                heads={k:bundle.pop(k) for k in ("mlp","tcn")}
                if shared.exists():
                    old=torch.load(shared,map_location="cpu",weights_only=True)
                    for k in ("center","scale","intercept","ridge"):
                        torch.testing.assert_close(old[k],bundle[k],rtol=0,atol=0)
                else:
                    atomic_save(shared,bundle)
                atomic_save(model,heads)
                write(receipt,dict(inputs=ident,stats=stats,heads_sha=sha(model),ridge_sha=sha(shared)))
            r=read(receipt)
            if not warm and r["inputs"]!=ident:
                raise ValueError("Changed training recipe")
            if r["heads_sha"]!=sha(model) or r["ridge_sha"]!=sha(shared):
                raise ValueError("Changed weights")
            for p in (shared,model,receipt):
                key=p.as_posix()
                files[key]=sha(p)
                if warm and old_lock[key]!=files[key]:
                    raise ValueError("Changed historical weights")
        print(f,"historical" if warm else "refit",flush=True)
    locked(ROOT/"training_lock.json",dict(files=files))


if __name__=="__main__":
    main()
