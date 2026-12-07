"""Rebuild the Weather OLinear forecast cache from byte-preserving Git parts."""
import argparse
import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile


ROOT = Path(__file__).resolve().parent / "reports_cross/cache/weather_OLinear_96"
SIZE = 48 * 1024 * 1024


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def pack(root, expected):
    source = root / "base.npy"
    if digest(source) != expected:
        raise ValueError("Cache does not match the original experiment")
    parts = root / "base_parts"
    parts.mkdir(exist_ok=True)
    index = {}
    with source.open("rb") as f:
        for block in iter(lambda: f.read(SIZE), b""):
            name = f"part{len(index):03d}.bin"
            (parts / name).write_bytes(block)
            index[name] = hashlib.sha256(block).hexdigest()
    (parts / "index.json").write_text(json.dumps(index, indent=2) + "\n", encoding="utf8")


def restore(root, expected):
    target = root / "base.npy"
    if target.exists():
        if digest(target) != expected:
            raise ValueError(f"Existing cache differs, left untouched: {target}")
        return target
    parts = root / "base_parts"
    index = json.loads((parts / "index.json").read_text(encoding="utf8"))
    with NamedTemporaryFile(dir=root, delete=False) as f:
        tmp = Path(f.name)
    try:
        h = hashlib.sha256()
        with tmp.open("wb") as out:
            for i in range(len(index)):
                name = f"part{i:03d}.bin"
                block = (parts / name).read_bytes()
                if hashlib.sha256(block).hexdigest() != index[name]:
                    raise ValueError(f"Corrupt part: {name}")
                h.update(block)
                out.write(block)
        if h.hexdigest() != expected:
            raise ValueError("Restored cache does not match the experiment")
        if not target.exists():
            tmp.replace(target)
        if digest(target) != expected:
            raise ValueError("Cache verification failed")
        return target
    finally:
        tmp.unlink(missing_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pack", action="store_true", help="Regenerate parts from the verified cache")
    args = parser.parse_args()
    expected = json.loads((ROOT / "meta.json").read_text(encoding="utf8"))["identity"]["files"]["base.npy"]
    if args.pack:
        pack(ROOT, expected)
    print(restore(ROOT, expected), expected)
