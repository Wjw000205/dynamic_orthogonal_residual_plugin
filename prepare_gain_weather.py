"""Append the official 2022 WS Beutenberg roof observations to the 2021 grid."""
import hashlib
import json
from pathlib import Path
import urllib.request
import zipfile

import numpy as np
import pandas as pd

from native import sha, write
from prepare_weather_extension import BASE, INDEX, LICENSE


ROOT = Path(__file__).resolve().parent
OLD = ROOT / "reports_adaptive/data"
OUT = ROOT / "reports_gain/data"
PRIOR_RECEIPT = "9638f7fff3a7d38624b25c27ca4583b90634e34cc9522d82092dd1b05286473a"
ARCHIVES = {
    "2022a": "bc329f337ff696ababae0c5ebc279039b2b5f9cea07f5b60e96659ff7dd81656",
    "2022b": "980c6ef21c7b4bb8c9d49d50c8dc81a7c4c6b86036bab169b392791a1870fd1a",
}


def station(period, expected_columns):
    stem = f"mpi_roof_{period}"
    path = OUT / "source" / (stem + ".zip")
    if not path.exists():
        with urllib.request.urlopen(BASE + path.name, timeout=60) as stream:
            content = stream.read()
        if hashlib.sha256(content).hexdigest() != ARCHIVES[period]:
            raise ValueError(f"Changed public archive {period}")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
    if sha(path) != ARCHIVES[period]:
        raise ValueError(f"Wrong archive digest {period}")
    with zipfile.ZipFile(path) as archive:
        frame = pd.read_csv(archive.open(stem + ".csv"), encoding="latin1")
    frame.index = pd.to_datetime(frame.pop("Date Time"), format="%d.%m.%Y %H:%M:%S")
    if list(frame.columns) != expected_columns:
        raise ValueError(f"Station column order changed {period}")
    return frame


def runs(index):
    if index.empty:
        return []
    groups = np.split(index, np.flatnonzero(np.diff(index.values) != np.timedelta64(10, "m")) + 1)
    return [dict(start=str(g[0]), end=str(g[-1]), rows=len(g)) for g in groups]


def clean(frame):
    grid = pd.date_range("2022-01-01 00:10", "2023-01-01 00:00", freq="10min")
    if not frame.index.isin(grid).all():
        raise ValueError("Unexpected off-grid or out-of-year observations")
    duplicates = frame[frame.index.duplicated(keep=False)]
    differences = duplicates.groupby(level=0).nunique(dropna=False)
    if (differences > 1).any().any():
        raise ValueError("Conflicting observations at the same timestamp")
    delta = frame.index.to_series().diff()
    jumps = [dict(previous=str(frame.index[i-1]), current=str(frame.index[i]))
             for i in range(1,len(frame)) if delta.iloc[i] != pd.Timedelta(minutes=10)]
    unique = frame.loc[~frame.index.duplicated(keep="first")]
    missing = grid.difference(unique.index)
    if not unique.index.is_monotonic_increasing:
        raise ValueError("Time reversal remains after removing exact duplicates")
    bad = ~np.isfinite(unique) | unique.eq(-9999.)
    aligned = unique.reindex(grid)
    valid = ~bad.any(axis=1).reindex(grid, fill_value=True).to_numpy()
    info = dict(
        original_rows=len(frame), unique_observed_rows=len(unique),
        duplicate_rows_removed=len(frame)-len(unique),
        duplicate_timestamps=list(map(str,duplicates.index.unique())), conflicting_duplicates=0,
        raw_clock_discontinuities=jumps, absent_ticks=len(missing), absent_runs=runs(missing),
        invalid_observed_rows=int(bad.any(axis=1).sum()),
        invalid_by_native_column={k:int(v) for k,v in bad.sum().items()},
        nonfinite_observed_cells=int((~np.isfinite(unique.to_numpy())).sum()),
        sentinel_cells=int(unique.eq(-9999.).to_numpy().sum()),
        start=str(grid[0]), end=str(grid[-1]), rows=len(grid), valid_rows=int(valid.sum()),
        invalid_runs=runs(grid[~valid]),
    )
    return aligned,valid,info


def main():
    prior_path = OLD / "source_receipt.json"
    if sha(prior_path) != PRIOR_RECEIPT:
        raise ValueError("Previous station receipt changed")
    prior = json.loads(prior_path.read_text(encoding="utf8"))
    old = {}
    for name, digest in prior["files"].items():
        if sha(OLD/name) != digest:
            raise ValueError(f"Previous array changed {name}")
        old[name] = np.load(OLD/name,allow_pickle=False)
    aliases = prior["official_to_native_columns"]
    if len(set(aliases.values())) != 21:
        raise ValueError("Expected 21 distinct native channels")
    halves = {period:station(period,list(aliases)) for period in ARCHIVES}
    new,valid,details = clean(pd.concat(list(halves.values())).rename(columns=aliases))
    mean = np.asarray(prior["scaler_mean"])
    scale = np.asarray(prior["scaler_scale"])
    series = ((new.to_numpy()-mean)/scale).astype(np.float32)
    series[~valid] = np.nan
    extension = {"series.npy":series,"valid.npy":valid,
                 "timestamps.npy":new.index.to_numpy(dtype="datetime64[ns]")}
    arrays = {name:np.concatenate([old[name],values]) for name,values in extension.items()}
    stamps = arrays["timestamps.npy"]
    if not np.all(np.diff(stamps)==np.timedelta64(10,"m")):
        raise ValueError("Unexpected gap across years")
    np.testing.assert_array_equal(np.isfinite(arrays["series.npy"]).all(1), arrays["valid.npy"])
    if not np.isnan(arrays["series.npy"][~arrays["valid.npy"]]).all():
        raise ValueError("Partially masked invalid rows")
    for name,values in arrays.items():
        np.testing.assert_array_equal(values[:len(old[name])],old[name])
        np.save(OUT/name,values,allow_pickle=False)
    sources = {period:dict(url=BASE+f"mpi_roof_{period}.zip",sha256=digest,rows=len(halves[period]))
               for period,digest in ARCHIVES.items()}
    receipt = dict(
        attribution=prior["attribution"], index_url=INDEX, license=LICENSE,
        archive_sources={**prior["archive_sources"],**sources},
        prior_receipt_sha256=PRIOR_RECEIPT, prior_files=prior["files"],
        prior_arrays_unchanged=True, original_file_sha256=prior["original_file_sha256"],
        original_manifest_sha256=prior["original_manifest_sha256"],
        official_to_native_columns=aliases, scaler_mean=mean.tolist(), scaler_scale=scale.tolist(),
        processing="Keep one copy of exactly repeated observations. Reindex the station clock every ten minutes. "
                   "Set every channel to NaN and valid=false at absent times or if any raw channel is nonfinite "
                   "or -9999. Use archived native training mean and population scale, then cast to float32.",
        extension=details,
        combined=dict(rows=len(stamps),valid_rows=int(arrays["valid.npy"].sum()),
                      start=str(stamps[0]),end=str(stamps[-1]),interval_minutes=10,
                      timestamps_unique=True),
        preparation_code=sha(Path(__file__)),files={name:sha(OUT/name) for name in arrays},
    )
    write(OUT/"source_receipt.json",receipt)
    print(receipt["combined"])
    print(details["invalid_runs"])


if __name__ == "__main__":
    main()
