"""Replay frozen native Weather OLinear on the common 2025 Weather timeline."""
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from native import sha, write

ROOT = Path(__file__).resolve().parent
TASK = "weather_OLinear_96"
OLD = ROOT / "reports" / TASK
ONLINE = ROOT / "reports_online"
OUT = ROOT / "reports_cross/cache" / TASK
VENDOR = ROOT / "vendor/OLinear"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def checked(path, digest):
    if sha(path) != digest:
        raise ValueError(f"Changed input {path}")
    return path


def tick(date):
    return int(np.datetime64(date, "s").astype(np.int64) // 600)


@torch.inference_mode()
def prepare():
    cache = OLD / "cache"
    manifest = read(cache / "manifest.json")
    origin = read(OLD / "provenance.json")
    data = ONLINE / "data"
    receipt = read(data / "source_receipt.json")
    for name, digest in read(ONLINE / "timeline.json")["data"].items():
        checked(data / name, digest)
    for name in ("series.npy", "test_origins.npy", "test.npy"):
        checked(cache / name, manifest["files"][name])
    channels = manifest["columns"]
    if (channels != manifest["targets"] or manifest["target_indices"] != list(range(21))
            or (manifest["L"], manifest["H"]) != (96, 96)):
        raise ValueError("Wrong native Weather schema")
    for key in ("scaler_mean", "scaler_scale"):
        np.testing.assert_array_equal(manifest[key], receipt[key])
    reference = ROOT / "reports/weather_DLinear_96/cache"
    dlinear = read(checked(reference / "manifest.json", receipt["original_manifest_sha256"]))
    if dlinear["columns"] != list(receipt["official_to_native_columns"].values()):
        raise ValueError("Extension column mapping changed")
    old_series = np.load(cache / "series.npy")
    np.testing.assert_array_equal(old_series, np.load(checked(reference/"series.npy",dlinear["files"]["series.npy"])))
    native = checked(OLD / "resolved_configs/native.json", origin["native_config_id"])
    config = SimpleNamespace(**read(native))
    config.root_path = str(OLD / "inputs")
    for name,digest in origin["matrix_hashes"].items():
        checked(OLD / "inputs" / name, digest)
    config.q_mat_file = str(OLD / "inputs" / config.q_mat_file)
    config.q_out_mat_file = str(OLD / "inputs" / config.q_out_mat_file)
    checkpoint, = (OLD / "ckpt").glob("*/checkpoint.pth")
    checked(checkpoint, origin["checkpoint_hash"])
    commit = subprocess.check_output(["git","-C",str(VENDOR),"rev-parse","HEAD"],text=True).strip()
    if commit != origin["backbone_commit"]:
        raise ValueError("Wrong OLinear revision")
    sys.path.insert(0,str(VENDOR))
    from model.OLinear import Model
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = Model(config).float().to(device)
    model.load_state_dict(torch.load(checkpoint,map_location=device,weights_only=True))
    model.eval().requires_grad_(False)

    def forecast(series, ids):
        x = torch.from_numpy(series[ids[:,None]+np.arange(-96,0)]).to(device)
        return model(x).cpu().numpy()

    old_ids = np.load(cache / "test_origins.npy")
    old_base = np.load(cache / "test.npy", mmap_mode="r")
    batch_size = config.test_batch_size
    starts = np.linspace(0,len(old_ids)//batch_size-1,8,dtype=int)*batch_size
    ix = (starts[:,None]+np.arange(batch_size)).ravel()
    expected = old_base[ix]
    actual = np.concatenate([forecast(old_series,old_ids[j]) for j in np.array_split(ix,8)])
    np.testing.assert_allclose(actual,expected,rtol=2e-5,atol=2e-5)
    parity = float(np.abs(actual-expected).max())
    print("Parity",len(ix),parity,flush=True)

    stamps = np.load(data/"timestamps.npy").astype("datetime64[s]").astype(np.int64)
    if np.any(stamps%600) or np.any(np.diff(stamps)!=600):
        raise ValueError("Unexpected station clock")
    start = np.searchsorted(stamps,tick("2024-07-01")*600)
    ticks = stamps[start:]//600
    series = np.load(data/"series.npy",mmap_mode="r")[start:]
    if series.dtype!=np.float32 or series.shape!=(len(ticks),21):
        raise ValueError("Unexpected extension shape")
    bad = np.r_[0,(~np.isfinite(series).all(axis=1)).cumsum()]
    ids = np.arange(96,len(ticks))
    ids = ids[bad[ids]==bad[ids-96]]
    OUT.mkdir(exist_ok=True,parents=True)
    np.save(OUT/"series.npy",series)
    np.save(OUT/"ticks.npy",ticks)
    tmp = OUT/"base.tmp.npy"
    base = np.lib.format.open_memmap(tmp,mode="w+",dtype=np.float32,shape=(len(ticks),96,21))
    base[:] = np.nan
    for i in range(0,len(ids),batch_size):
        batch = ids[i:i+batch_size]
        pred = forecast(series,batch)
        if not np.isfinite(pred).all():
            raise ValueError("Nonfinite OLinear prediction")
        base[batch] = pred
    base.flush()
    del base
    tmp.replace(OUT/"base.npy")
    valid = np.arange(336,len(ticks)-96+1)
    valid = valid[bad[valid+96]==bad[valid-336]]
    if not np.isin(valid,ids).all():
        raise ValueError("Missing native forecast")
    count = 0
    for f in read(ONLINE/"protocol.json")["months"]:
        begin = tick(f)+int(f=="2025-01")
        end = tick(np.datetime64(f,"M")+1)
        ev = ticks[valid]
        actual_ids = ev[(ev>=begin)&(ev+96<=end)]
        np.testing.assert_array_equal(actual_ids,read(ONLINE/f/"windows.json")["evaluation"])
        count += len(actual_ids)
    identity = dict(task=TASK,history=96,plugin_history=336,horizon=96,
                    checkpoint=checkpoint.relative_to(ROOT).as_posix(),base_checkpoint=sha(checkpoint),
                    native_commit=commit,native_config=sha(native),matrices=origin["matrix_hashes"],
                    native_manifest=sha(cache/"manifest.json"),reference_manifest=sha(reference/"manifest.json"),
                    extension=sha(data/"source_receipt.json"),source=sha(__file__),device=str(device),
                    torch=str(torch.__version__),parity_n=len(ix),parity_max_abs=parity,
                    scaler_mean=receipt["scaler_mean"],scaler_scale=receipt["scaler_scale"],
                    native_to_reference=dict(zip(channels,dlinear["columns"])),
                    matched_origins=count,forecasts=len(ids),
                    files={name:sha(OUT/name) for name in ("series.npy","base.npy","ticks.npy")})
    meta = dict(channels=channels,identity=identity,first_allowed=int(ticks[0]),
                test_start=tick("2025-01-01T00:10"),test_end=tick("2026-01-01"))
    write(OUT/"meta.json",meta)
    print("Native forecasts",len(ids),"matched origins",count)


if __name__=="__main__":
    prepare()
