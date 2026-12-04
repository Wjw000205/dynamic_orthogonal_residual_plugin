"""Fresh common v3/v4 experts. Preserve the earlier development archive unchanged."""
import torch

from online_data import Timeline,PLAN,ROOT
from component_v06 import atomic_save
import gain_heads
from native import sha,write
from oci_study import read
from weather_roll_data import locked


def main():
    t=Timeline()
    code={p:sha(p) for p in ("train_online.py","online_data.py","gain_data.py","gain_heads.py","orthogonal_bands.py")}
    files=dict(code)
    for p in (ROOT/"protocol.json",ROOT/"timeline.json"):
        files[p.as_posix()]=sha(p)
    for fold in PLAN["months"]:
        folder=ROOT/fold
        windows=t.windows(fold)
        shared=folder/"ridge.pt"
        fit=None
        for seed in PLAN["seeds"]:
            dest=folder/str(seed)
            dest.mkdir(parents=True,exist_ok=True)
            weights,receipt=dest/"heads.pt",dest/"fit.json"
            ident=dict(fold=fold,seed=seed,code=code,windows=sha(folder/"windows.json"),timeline=sha(ROOT/"timeline.json"))
            if not receipt.exists():
                if fit is None:
                    fit=t.pack(windows["fit"])
                bundle,stats=gain_heads.fit(*fit,seed)
                heads={k:bundle.pop(k) for k in ("mlp","tcn")}
                if shared.exists():
                    old=torch.load(shared,map_location="cpu",weights_only=True)
                    for k in ("center","scale","intercept","ridge"):
                        torch.testing.assert_close(old[k],bundle[k],rtol=0,atol=0)
                else:
                    atomic_save(shared,bundle)
                atomic_save(weights,heads)
                write(receipt,dict(inputs=ident,stats=stats,heads_sha=sha(weights),ridge_sha=sha(shared)))
            r=read(receipt)
            if r["inputs"]!=ident or r["heads_sha"]!=sha(weights) or r["ridge_sha"]!=sha(shared):
                raise ValueError("Changed inputs or weights")
            for path in (shared,weights,receipt,folder/"windows.json"):
                files[path.as_posix()]=sha(path)
        print(fold,"refit",flush=True)
    locked(ROOT/"training_lock.json",dict(files=files))


if __name__=="__main__":
    main()
