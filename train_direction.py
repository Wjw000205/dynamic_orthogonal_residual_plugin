"""Fresh expert fits on each locked blend fit grid. No calibration/evaluation labels in training."""
import argparse
from pathlib import Path

import torch
from threadpoolctl import threadpool_limits

import direction_heads as heads
from blend_data import Data, SEEDS, TASKS
from component_v06 import atomic_save
from native import sha, write
from oci_study import read
from train_gain import verify
from train_k import difference, tensors
from weather_roll_data import locked

ROOT = Path("reports_direction")
CODE = ("train_direction.py", "direction_heads.py", "cross_heads.py", "gain_heads.py",
        "orthogonal_bands.py", "blend_data.py", "k_data.py", "cross_study.py",
        "online_data.py", "train_k.py", "component_v06.py")


def train(task):
    data = Data(task)
    dest = ROOT / task
    source = data.root / "training_lock.json"
    verify(source)
    paths = [source, ROOT/"protocol.json", *(Path(p) for p in CODE)]
    files = {**data.files, **{p.as_posix():sha(p) for p in paths}}
    common = dict(version=heads.VERSION, task=task, base=data.binding,
                  channels=list(data.channels), files=files.copy())
    locked(dest/"inputs.json", common)
    identity = sha(dest/"inputs.json")
    files[(dest/"inputs.json").as_posix()] = identity
    for fold in data.folds:
        w = data.blocks[fold]
        archive = data.root / fold
        win = archive / "windows.json"
        if read(win) != w or max(w["fit"])+96 > min(w["p0"]+w["p1"]+w["p2"]+w["p3"]):
            raise ValueError("Changed fit grid or unsettled labels")
        pack = None
        worst = 0.
        for seed in SEEDS:
            folder = dest / fold / str(seed)
            path, receipt = folder/"experts.pt", folder/"fit.json"
            refs = [win, archive/"ridge.pt", archive/str(seed)/"heads.pt"]
            sources = {p.as_posix():sha(p) for p in refs}
            files.update(sources)
            key = dict(inputs=identity, task=task, fold=fold, seed=seed, archive=sources)
            if not receipt.exists():
                if pack is None:
                    pack = data.pack(w["fit"])
                bundle, stats = heads.fit(*pack, seed, data.channels)
                bundle["identity"] = key
                # Compare only after fitting, never substitute archived parameters.
                parity = dict(ridge_max_abs=difference(bundle["original"], tensors(refs[1])),
                              neural_max_abs=difference(bundle["original"], tensors(refs[2])))
                atomic_save(path, bundle)
                write(receipt, dict(identity=key, task=task, fold=fold, seed=seed, base=data.binding,
                                    stats=stats, parity=parity, experts_sha=sha(path)))
            r = read(receipt)
            if r["identity"] != key or r["experts_sha"] != sha(path):
                raise ValueError("Changed fit artifact " + str(path))
            worst = max(worst, *r["parity"].values())
            files[path.as_posix()] = r["experts_sha"]
            files[receipt.as_posix()] = sha(receipt)
        print(task, fold, "max weight drift", worst, flush=True)
    lock = dest/"training_lock.json"
    locked(lock, dict(version=heads.VERSION, task=task, folds=data.folds, seeds=SEEDS, files=files))
    verify(lock)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tasks", nargs="*")
    args = parser.parse_args()
    torch.set_num_threads(1)
    with threadpool_limits(limits=1, user_api="blas"):
        for name in args.tasks or sorted(TASKS):
            train(name)
