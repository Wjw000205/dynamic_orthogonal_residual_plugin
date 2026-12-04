"""Store the exact compressed paired panel in portable pieces and verify before restoration."""
import argparse
import hashlib
import json
from pathlib import Path

ROOT=Path("reports_gain")
PANEL=ROOT/"origins.csv.gz"
CHUNKS=ROOT/"panel_parts"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def expected():
    return json.loads((ROOT/"evaluation.json").read_text(encoding="utf8"))["files"][PANEL.as_posix()]


def pack():
    data=PANEL.read_bytes()
    if digest(data)!=expected():
        raise ValueError("Panel differs from the evaluation receipt")
    CHUNKS.mkdir(exist_ok=True)
    size=48*1024*1024
    files={}
    for i in range(0,len(data),size):
        chunk=data[i:i+size]
        name=f"part{i//size:03d}.bin"
        (CHUNKS/name).write_bytes(chunk)
        files[name]=digest(chunk)
    (CHUNKS/"index.json").write_text(json.dumps(files,indent=2),encoding="utf8")


def restore():
    files=json.loads((CHUNKS/"index.json").read_text(encoding="utf8"))
    chunks=[]
    for name,sha in sorted(files.items()):
        data=(CHUNKS/name).read_bytes()
        if digest(data)!=sha:
            raise ValueError(f"Changed chunk {name}")
        chunks.append(data)
    raw=b"".join(chunks)
    if digest(raw)!=expected():
        raise ValueError("Reconstructed bytes disagree with score receipt")
    if PANEL.exists():
        if digest(PANEL.read_bytes())!=expected():
            raise ValueError("Existing panel differs; preserve it before restoring")
    else:
        PANEL.write_bytes(raw)
    print(PANEL,len(raw),digest(raw))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pack",action="store_true")
    if parser.parse_args().pack:
        pack()
    restore()
