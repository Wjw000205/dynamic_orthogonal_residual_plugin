"""Extend the frozen Weather timeline with newly observed Beutenberg records."""
import hashlib
import json
from pathlib import Path
import urllib.request
import zipfile

import numpy as np
import pandas as pd

from native import sha, write
from prepare_weather_extension import BASE, INDEX, LICENSE, station_frame

ROOT = Path(__file__).resolve().parent
OLD = ROOT / "reports_weather_split/data"
OUT = ROOT / "reports_adaptive/data"
FILE = "mpi_roof_2021b.zip"
EXPECTED = "772869a7204f2bdf95154334f6314c3cd8a32c3c4df44d95ffa4ab904a5b058c"


def second_half():
    source = OUT / "source" / FILE
    if not source.exists():
        with urllib.request.urlopen(BASE + FILE, timeout=60) as stream:
            data = stream.read()
        if hashlib.sha256(data).hexdigest() != EXPECTED:
            raise ValueError("MPI 2021b archive checksum changed")
        source.parent.mkdir(parents=True, exist_ok=True)
        source.write_bytes(data)
    if sha(source) != EXPECTED:
        raise ValueError("2021b source identity mismatch")
    with zipfile.ZipFile(source) as archive:
        frame = pd.read_csv(archive.open("mpi_roof_2021b.csv"), encoding="latin1")
    frame.index = pd.to_datetime(frame.pop("Date Time"), format="%d.%m.%Y %H:%M:%S")
    return frame


def main():
    old = json.loads((OLD / "source_receipt.json").read_text(encoding="utf8"))
    for file, checksum in old["files"].items():
        if sha(OLD / file) != checksum:
            raise ValueError(f"Changed first-half array {file}")
    first, new = station_frame("2021a"), second_half()
    if not first.columns.equals(new.columns) or list(first.columns) != list(old["official_to_native_columns"]):
        raise ValueError("Station schema changed")
    aliases = old["official_to_native_columns"]
    if len(set(aliases.values())) != 21:
        raise ValueError("Expected 21 distinct mapped channel names")
    frame = pd.concat([first, new]).rename(columns=aliases)
    stamps = frame.index.to_numpy(dtype="datetime64[ns]")
    if not np.all(np.diff(stamps) == np.timedelta64(10, "m")):
        raise ValueError("Station clock discontinuity or duplicate")
    mean = np.array(old["scaler_mean"])
    scale = np.array(old["scaler_scale"])
    raw = frame.to_numpy()
    missing = ~np.isfinite(raw) | (raw == -9999.)
    valid = ~missing.any(axis=1)
    series = ((raw - mean) / scale).astype("float32")
    series[~valid] = np.nan
    for name, values in (("timestamps", stamps), ("series", series), ("valid", valid)):
        np.testing.assert_array_equal(values[:len(first)], np.load(OLD / (name + ".npy")))
        np.save(OUT / (name + ".npy"), values, allow_pickle=False)
    sources = {"2021a": old["archive_sources"]["2021a"], "2021b": dict(url=BASE + FILE, sha256=EXPECTED)}
    receipt = dict(
        attribution=old["attribution"], index_url=INDEX, license=LICENSE, archive_sources=sources,
        prior_receipt_sha256=sha(OLD / "source_receipt.json"), original_file_sha256=old["original_file_sha256"],
        original_manifest_sha256=old["original_manifest_sha256"], official_to_native_columns=aliases,
        scaler_mean=mean.tolist(), scaler_scale=scale.tolist(),
        overlap=dict(rows=len(first), start=str(first.index[0]), end=str(first.index[-1]),
                     timestamps_series_valid_identical=True, upstream_benchmark_check=old["overlap"]),
        extension=dict(rows=len(new), valid_rows=int(valid[len(first):].sum()), start=str(new.index[0]),
                       end=str(new.index[-1]), interval_minutes=10, timestamps_unique=True,
                       invalid_by_native_column=dict(zip(frame.columns, missing[len(first):].sum(0).tolist())),
                       invalid_timestamps=[str(t) for t in new.index[~valid[len(first):]]]),
        combined=dict(rows=len(frame), valid_rows=int(valid.sum()), interval_minutes=10,
                      start=str(frame.index[0]), end=str(frame.index[-1])),
        processing=old["processing"], preparation_code=sha(Path(__file__)),
        files={name: sha(OUT / name) for name in ("series.npy","timestamps.npy","valid.npy")})
    write(OUT / "source_receipt.json", receipt)
    print(receipt["combined"])
    print(receipt["extension"]["invalid_timestamps"])


if __name__ == "__main__":
    main()
