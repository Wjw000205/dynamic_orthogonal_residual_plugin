"""Verify MPI Beutenberg station identity and prepare fixed-scale 2021 observations."""
import hashlib
import io
import json
from pathlib import Path
import urllib.request
import zipfile

import numpy as np
import pandas as pd

from native import sha, write

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "reports_weather_split/data"
CACHE = ROOT / "reports/weather_DLinear_96/cache"
INDEX = "https://www.bgc-jena.mpg.de/wetter/weather_data.html"
BASE = "https://www.bgc-jena.mpg.de/wetter/data/"
LICENSE = "https://creativecommons.org/licenses/by/4.0/"
ARCHIVES = {
    "2020b": "c37eca910ee2803b17b8c587f3194bc7625abf994576c50f32538dd7cb65ac77",
    "2021a": "3785931544fef3e66166e0b3cb1ec4496ee5e92042e7de0d1a094fac64311668",
}


def station_frame(period):
    stem = "mpi_roof_" + period
    path = OUT / "source" / (stem + ".zip")
    if not path.exists():
        with urllib.request.urlopen(BASE + path.name, timeout=60) as source:
            data = source.read()
        if hashlib.sha256(data).hexdigest() != ARCHIVES[period]:
            raise ValueError(f"Source archive changed: {path.name}")
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_bytes(data)
    if sha(path) != ARCHIVES[period]:
        raise ValueError(f"Invalid source SHA-256: {path.name}")
    with zipfile.ZipFile(path) as z:
        frame = pd.read_csv(io.BytesIO(z.read(stem + ".csv")), encoding="latin1")
    frame.index = pd.to_datetime(frame.pop("Date Time"), format="%d.%m.%Y %H:%M:%S")
    if not frame.index.is_unique or not (frame.index.to_series().diff().iloc[1:] == pd.Timedelta(minutes=10)).all():
        raise ValueError("Station timestamps contain duplicates or gaps")
    return frame


def main():
    meta = json.loads((CACHE / "manifest.json").read_text())
    original = Path(meta["data_path"])
    if sha(original) != meta["data_sha256"]:
        raise ValueError("Historical Weather training data identity mismatch")
    native = pd.read_csv(original, parse_dates=["date"]).set_index("date")
    overlap, new = [station_frame(period) for period in ARCHIVES]
    if not new.columns.equals(overlap.columns):
        raise ValueError("Official station schema changed")
    # The benchmark converted ISO-8859-1 unit symbols to replacement characters and renamed CO2.
    aliases = {c: ("OT" if c == "CO2 (ppm)" else c.replace("²", "�").replace("µ", "�")) for c in new}
    ordered = list(aliases.values())
    if ordered != meta["columns"] or ordered != list(native) or len(set(ordered)) != len(ordered):
        raise ValueError("Channel identity mismatch")
    ref = native.loc[overlap.index[0]:]
    np.testing.assert_array_equal(ref.index.values, overlap.index.values)
    np.testing.assert_array_equal(ref.to_numpy(), overlap.to_numpy())
    if native.index[-1] + pd.Timedelta(minutes=10) != new.index[0]:
        raise ValueError("Extension does not follow the benchmark on the station clock")
    mean, scale = np.array(meta["scaler_mean"]), np.array(meta["scaler_scale"])
    if sha(CACHE / "series.npy") != meta["files"]["series.npy"]:
        raise ValueError("Native standardized series identity mismatch")
    # Confirm original scaler and transform precision by reproducing the whole historical overlap.
    np.testing.assert_array_equal(((overlap.to_numpy() - mean) / scale).astype(np.float32),
                                  np.load(CACHE / "series.npy", mmap_mode="r")[-len(overlap):])
    values = new.to_numpy()
    invalid = ~np.isfinite(values) | (values == -9999.)
    valid = ~invalid.any(axis=1)
    series = ((values - mean) / scale).astype(np.float32)
    series[~valid] = np.nan
    stamps = new.index.to_numpy(dtype="datetime64[ns]")
    for name, data in (("series", series), ("timestamps", stamps), ("valid", valid)):
        np.save(OUT / (name + ".npy"), data, allow_pickle=False)
    receipt = dict(
        attribution="Max Planck Institute for Biogeochemistry, WS Beutenberg roof station, Jena. Original half-year station records.",
        index_url=INDEX, license=LICENSE,
        archive_sources={k: dict(url=BASE + f"mpi_roof_{k}.zip", sha256=v) for k, v in ARCHIVES.items()},
        original_file_sha256=meta["data_sha256"], original_manifest_sha256=sha(CACHE / "manifest.json"),
        official_to_native_columns=aliases, scaler_mean=mean.tolist(), scaler_scale=scale.tolist(),
        overlap=dict(rows=len(overlap), start=str(overlap.index[0]), end=str(overlap.index[-1]),
                     all_timestamps_equal=True, all_raw_values_equal=True, all_transformed_values_equal=True),
        extension=dict(rows=len(new), valid_rows=int(valid.sum()), start=str(new.index[0]), end=str(new.index[-1]),
                       interval_minutes=10, timestamps_unique=True,
                       invalid_by_native_column=dict(zip(ordered,invalid.sum(0).tolist())),
                       invalid_timestamps=[str(t) for t in new.index[~valid]]),
        processing="Canonical native column order and original train mean/scale. Missing row (any nonfinite or -9999) marked False and set to NaN. Retained original regular station timestamps; no interpolation. Use only origins with all rows valid in history and forecast.",
        preparation_code=sha(Path(__file__)),
        files={f:sha(OUT/f) for f in ("series.npy","timestamps.npy","valid.npy")})
    write(OUT / "source_receipt.json", receipt)
    print(f"Matched {len(overlap)} historical rows; exported {int(valid.sum())}/{len(new)} valid extension rows.")


if __name__ == "__main__":
    main()
