"""Append the 2025 WS Beutenberg roof archive on the original Weather training scale."""
import hashlib
import json
from pathlib import Path
import urllib.request
import zipfile

import numpy as np
import pandas as pd

from native import sha, write
from prepare_soft_weather import runs
from prepare_weather_extension import BASE, INDEX, LICENSE

ROOT = Path(__file__).resolve().parent
OLD = ROOT / "reports_cal/data"
OUT = ROOT / "reports_online/data"
PREVIOUS_SHA = "ee638d72493973ee9b5a57eb18974f422e67db8a36c44821dd43e4845b88de16"
ARCHIVE_SHA = "03c2d7bf9db265628edb60110f8a7368cf1c0be99bfc90fa32bb166ba6aa489c"
URL = BASE + "mpi_roof_2025.zip"


def observations(aliases):
    path = OUT / "source/mpi_roof_2025.zip"
    if not path.exists():
        with urllib.request.urlopen(URL, timeout=90) as stream:
            data = stream.read()
        if hashlib.sha256(data).hexdigest() != ARCHIVE_SHA:
            raise ValueError("Official archive changed")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    if sha(path) != ARCHIVE_SHA:
        raise ValueError("Archive digest mismatch")
    with zipfile.ZipFile(path) as archive:
        frame = pd.read_csv(archive.open("mpi_roof_2025.csv"), encoding="latin1")
    frame.index = pd.to_datetime(frame.pop("Date Time"), format="%d.%m.%Y %H:%M:%S")
    if list(frame.columns) != list(aliases) or len(set(aliases.values())) != 21:
        raise ValueError("Unexpected station schema")
    frame = frame.rename(columns=aliases)
    grid = pd.date_range("2025-01-01 00:10", "2026-01-01 00:00", freq="10min")
    if not frame.index.isin(grid).all():
        raise ValueError("Unexpected off-grid observations")
    duplicates = frame[frame.index.duplicated(keep=False)]
    if (duplicates.groupby(level=0).nunique(dropna=False) > 1).any().any():
        raise ValueError("Conflicting observations at the same timestamp")
    unique = frame.loc[~frame.index.duplicated(keep="first")]
    if not unique.index.is_monotonic_increasing:
        raise ValueError("Clock reversal after deduplication")
    missing = grid.difference(unique.index)
    bad = ~np.isfinite(unique) | unique.eq(-9999.)
    valid = ~bad.any(axis=1).reindex(grid, fill_value=True).to_numpy()
    jumps = np.flatnonzero(np.diff(frame.index.values) != np.timedelta64(10, "m"))
    details = dict(
        original_rows=len(frame), unique_observed_rows=len(unique),
        duplicate_rows_removed=len(frame)-len(unique), conflicting_duplicates=0,
        duplicate_timestamps=list(map(str, duplicates.index.unique())),
        raw_clock_discontinuities=[dict(previous=str(frame.index[i]), current=str(frame.index[i+1]))
                                   for i in jumps],
        absent_ticks=len(missing), absent_runs=runs(missing),
        invalid_observed_rows=int(bad.any(axis=1).sum()),
        invalid_by_native_column={k:int(v) for k,v in bad.sum().items()},
        nonfinite_observed_cells=int((~np.isfinite(unique.to_numpy())).sum()),
        sentinel_cells=int(unique.eq(-9999.).to_numpy().sum()),
        start=str(grid[0]), end=str(grid[-1]), rows=len(grid), valid_rows=int(valid.sum()),
        invalid_runs=runs(grid[~valid]))
    return unique.reindex(grid), valid, details


def support(stamps, valid):
    ticks = stamps.astype("datetime64[s]").astype("int64") // 600
    bad = np.r_[0, (~valid).cumsum()]
    ids = np.arange(336, len(ticks)-96+1)
    good = ticks[ids[bad[ids+96] == bad[ids-336]]]

    def count(lo, hi):
        return int(((good>=lo) & (good+96<=hi)).sum())

    for month in range(1,13):
        m = np.datetime64(f"2025-{month:02d}", "M")
        a,b = [int(v.astype("datetime64[s]").astype("int64")//600) for v in (m,m+1)]
        fit = count(a-35*144,a-14*144)
        legacy = count(a-14*144,a-7*144)
        yield dict(month=str(m), fit_available=fit, fit_used=min(fit,384),
                   legacy_available=legacy, legacy_used=min(legacy,256),
                   **{f"p{j}":count(a-(4-j)*504,a-(3-j)*504) for j in range(4)},
                   evaluation=count(a+int(month==1),b))


def main():
    prior_path = OLD/"source_receipt.json"
    if sha(prior_path) != PREVIOUS_SHA:
        raise ValueError("Previous station receipt changed")
    prior = json.loads(prior_path.read_text(encoding="utf8"))
    new,valid,details = observations(prior["official_to_native_columns"])
    series = ((new.to_numpy()-np.asarray(prior["scaler_mean"]))/np.asarray(prior["scaler_scale"])).astype(np.float32)
    series[~valid] = np.nan
    extension = {"series.npy":series, "valid.npy":valid,
                 "timestamps.npy":new.index.to_numpy(dtype="datetime64[ns]")}
    arrays = {}
    for name,values in extension.items():
        if sha(OLD/name) != prior["files"][name]:
            raise ValueError(f"Previous array changed {name}")
        old = np.load(OLD/name,allow_pickle=False)
        arrays[name] = np.concatenate([old,values])
        np.testing.assert_array_equal(arrays[name][:len(old)],old)
    stamps = arrays["timestamps.npy"]
    valid = arrays["valid.npy"]
    if not np.all(np.diff(stamps)==np.timedelta64(10,"m")):
        raise ValueError("Unexpected clock discontinuity")
    np.testing.assert_array_equal(np.isfinite(arrays["series.npy"]).all(1),valid)
    if not np.isnan(arrays["series.npy"][~valid]).all():
        raise ValueError("Partially masked invalid rows")
    for name,values in arrays.items():
        np.save(OUT/name,values,allow_pickle=False)
    table = pd.DataFrame(support(stamps,valid))
    table.to_csv(OUT/"window_support.csv",index=False,lineterminator="\n")
    source = dict(url=URL,sha256=ARCHIVE_SHA,rows=details["original_rows"])
    receipt = dict(
        attribution="Max Planck Institute for Biogeochemistry, WS Beutenberg roof station, Jena.", index_url=INDEX, license=LICENSE,
        archive_sources={**prior["archive_sources"],"2025":source},
        prior_receipt_sha256=PREVIOUS_SHA, prior_files=prior["files"],prior_arrays_unchanged=True,
        original_file_sha256=prior["original_file_sha256"],
        original_manifest_sha256=prior["original_manifest_sha256"],
        official_to_native_columns=prior["official_to_native_columns"],
        scaler_mean=prior["scaler_mean"],scaler_scale=prior["scaler_scale"],processing=prior["processing"],
        extension=details,
        combined=dict(rows=len(stamps),valid_rows=int(valid.sum()),start=str(stamps[0]),end=str(stamps[-1]),
                      interval_minutes=10,timestamps_unique=True),
        preparation_code=sha(Path(__file__)),files={name:sha(OUT/name) for name in arrays},
        support_sha256=sha(OUT/"window_support.csv"))
    write(OUT/"source_receipt.json",receipt)
    print(table.to_string(index=False))
    print("Evaluation origins",table.evaluation.sum())
    print(receipt["combined"])
    print(details["invalid_runs"])


if __name__=="__main__":
    main()
