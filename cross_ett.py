"""Rebuild complete, first-target-indexed ETTh1 forecasts from frozen native weights."""
import argparse
import importlib
import json
from pathlib import Path, PureWindowsPath
import subprocess
import sys
from tempfile import NamedTemporaryFile
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from native import sha


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "reports_cross" / "cache"
TASKS = ("ETTh1_DLinear_96", "ETTh1_OLinear_96", "ETTh1_PatchTST_96")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def check(path, expected):
    if sha(path) != expected:
        raise ValueError(f"Changed ETTh1 input: {path}")


def native_inputs(folder, manifest):
    cache = folder / "cache"
    for name, digest in manifest["files"].items():
        check(cache / name, digest)
    csv = Path(manifest["data_path"])
    if not csv.exists():
        csv = ROOT / "reports" / "ETTh1_OLinear_96" / "inputs" / "ETTh1.csv"
    check(csv, manifest["data_sha256"])
    raw = pd.read_csv(csv)
    columns = list(raw.columns[1:])
    if (columns != manifest["columns"] or columns != manifest["targets"]
            or manifest["target_indices"] != list(range(7))):
        raise ValueError("Native input and target order do not match")
    stamp = pd.to_datetime(raw.date).to_numpy(dtype="datetime64[ns]")
    np.testing.assert_array_equal(stamp, np.load(cache / "timestamps.npy"))
    ticks = stamp.astype("datetime64[h]").astype(np.int64)
    np.testing.assert_array_equal(ticks.astype("datetime64[h]").astype("datetime64[ns]"), stamp)
    if np.any(np.diff(ticks) != 1):
        raise ValueError("Expected a contiguous hourly grid")
    train_stop = manifest["splits"]["fit"]["start"]
    data = raw[columns].to_numpy(dtype=np.float64)
    mean, scale = np.asarray(manifest["scaler_mean"]), np.asarray(manifest["scaler_scale"])
    np.testing.assert_allclose(data[:train_stop].mean(0), mean, atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(data[:train_stop].std(0), scale, atol=1e-12, rtol=1e-12)
    series = np.load(cache / "series.npy")
    np.testing.assert_array_equal(((data - mean) / scale).astype(np.float32), series)
    if not np.isfinite(series).all():
        raise ValueError("ETTh1 has missing values")
    return series, ticks


def frozen_model(folder, manifest, device):
    backbone = manifest["backbone"]
    vendor = ROOT / "vendor" / backbone
    commit = subprocess.check_output(["git", "-C", str(vendor), "rev-parse", "HEAD"], text=True).strip()
    if commit != manifest["backbone_commit"]:
        raise ValueError("Unexpected native source revision")
    native_root = vendor / "PatchTST_supervised" if backbone == "PatchTST" else vendor
    sys.path.insert(0, str(native_root))
    module = "model.OLinear" if backbone == "OLinear" else "models." + backbone
    model_type = importlib.import_module(module).Model
    config_file = folder / "resolved_configs" / "native.json"
    check(config_file, manifest["native_config_id"])
    config = SimpleNamespace(**read(config_file))
    if (config.seq_len, config.pred_len, config.enc_in) != (manifest["L"], 96, 7):
        raise ValueError("Unexpected native schema")
    if backbone == "OLinear":
        if manifest["matrix_train_rows"] != [0, manifest["splits"]["fit"]["start"]]:
            raise ValueError("Unexpected OLinear matrix training interval")
        for name, digest in manifest["matrix_hashes"].items():
            check(folder / "inputs" / name, digest)
        config.root_path = str(folder / "inputs")
        config.q_mat_file = str(folder / "inputs" / config.q_mat_file)
        config.q_out_mat_file = str(folder / "inputs" / config.q_out_mat_file)
    parts = PureWindowsPath(manifest["checkpoint"]).parts
    checkpoint = folder.joinpath(*parts[parts.index("ckpt"):])
    check(checkpoint, manifest["checkpoint_hash"])
    model = model_type(config).float().to(device)
    model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
    return model.requires_grad_(False).eval(), getattr(config, "test_batch_size", config.batch_size)


@torch.inference_mode()
def generate(task):
    folder = ROOT / "reports" / task
    cache = folder / "cache"
    manifest = read(cache / "manifest.json")
    if task != f'ETTh1_{manifest["backbone"]}_{manifest["H"]}':
        raise ValueError("Task binding mismatch")
    series, ticks = native_inputs(folder, manifest)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model, batch = frozen_model(folder, manifest, device)
    start = manifest["splits"]["test"]["start"]
    stop = manifest["splits"]["test"]["stop"]
    if start != manifest["splits"]["select"]["stop"]:
        raise ValueError("Expected native selection to end at the official test boundary")
    length = manifest["L"]
    origins = np.arange(start, len(series)-96+1)
    base = np.full((len(series),96,7), np.nan, dtype=np.float32)
    for pos in range(0,len(origins),batch):
        ix = origins[pos:pos+batch]
        x = torch.from_numpy(series[ix[:,None]+np.arange(-length,0)]).to(device)
        base[ix] = model(x)[:,-96:].cpu().numpy()
    if not np.isfinite(base[origins]).all():
        raise ValueError("Nonfinite native forecast")
    archived = np.load(cache / "test_origins.npy")
    reference = np.load(cache / "test.npy")
    np.testing.assert_array_equal(archived,np.arange(start,start+len(archived)))
    np.testing.assert_allclose(base[archived],reference,atol=2e-5,rtol=2e-5)
    identity = {k:manifest[k] for k in ("dataset","backbone","L","H","data_sha256",
        "backbone_commit","native_config_id","checkpoint_hash","scaler_mean","scaler_scale","scale")}
    identity.update(task=task, matrix_hashes=manifest.get("matrix_hashes",{}),
                    manifest_sha=sha(cache/"manifest.json"), code_sha=sha(__file__),
                    source_series_sha=manifest["files"]["series.npy"], device=str(device),
                    torch=str(torch.__version__), batch=batch, prediction_count=len(origins),
                    parity_origins=len(archived), parity_max_abs=float(np.abs(base[archived]-reference).max()))
    meta = dict(channels=manifest["columns"], identity=identity, L=length,
                first_allowed=int(ticks[start]), test_start=int(ticks[start]), test_end=int(ticks[stop]))
    OUT.mkdir(parents=True,exist_ok=True)
    with NamedTemporaryFile(dir=OUT,delete=False,suffix=".npz") as tmp:
        np.savez_compressed(tmp,series=series,base=base,ticks=ticks,meta=json.dumps(meta,allow_nan=False))
    Path(tmp.name).replace(OUT/(task+".npz"))
    print(task,identity["prediction_count"],identity["parity_origins"],identity["parity_max_abs"],flush=True)


def prepare(task):
    """Run each upstream repository in isolation because their layers packages collide."""
    if task not in TASKS:
        raise ValueError(task)
    path = OUT/(task+".npz")
    if not path.exists():
        subprocess.run([sys.executable,__file__,"--worker",task],check=True)
    with np.load(path,allow_pickle=False) as data:
        meta = json.loads(str(data["meta"]))
        identity = meta["identity"]
        if identity["task"] != task:
            raise ValueError("Cache task mismatch")
        check(ROOT/"reports"/task/"cache"/"manifest.json",identity["manifest_sha"])
        check(__file__,identity["code_sha"])
        return dict(series=data["series"],base=data["base"],ticks=data["ticks"],**meta)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker",choices=TASKS)
    args = parser.parse_args()
    if args.worker:
        generate(args.worker)
    else:
        for task in TASKS:
            prepare(task)
