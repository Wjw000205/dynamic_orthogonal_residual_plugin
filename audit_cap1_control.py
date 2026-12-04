"""Offline provenance and paired-table checks. This entry point never generates samples."""
import hashlib
import platform
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from adapt_v05 import SEEDS, read
from fit_coefficient_readout import OUT as HISTORY
from native import sha, write
from plugin import Plugin

OUT = Path("reports_cap1_control")
BASE = "8235a7842df59bf7732713b3c3a2191047e1df09"
FRESH = 319872019
OBSERVED = 119872019
ARMS = ("cap1_fixed", "cap6_fixed", "cap6_rotated", "v05_space")
HIST_NAMES = {"cap6_fixed": "fixed", "cap6_rotated": "rotated", "v05_space": "v05_space"}
METRICS = ("raw_mse", "gated_mse", "raw_mae", "gated_mae")


def dest(seed):
    return OUT / "runs" / str(seed) / "cap1_fixed"


def load_best(path):
    return torch.load(path, weights_only=True, map_location="cpu")


def pinned(path):
    archived = subprocess.check_output(["git", "show", BASE + ":" + path.as_posix()])
    assert sha(path) == hashlib.sha256(archived).hexdigest(), str(path)
    return sha(path)


def audit():
    manifest = read(HISTORY / "manifest.json")
    pinned(HISTORY / "manifest.json")
    for root, field in ((HISTORY, "files"), (Path("."), "sources")):
        for path, expected in manifest[field].items():
            assert sha(root / path) == expected, path
    origins = pd.read_csv(HISTORY / "origin_metrics.csv.gz")
    systems = pd.read_csv(HISTORY / "systems.csv")
    pairs = pd.read_csv(HISTORY / "paired_effects.csv")
    summary = pd.read_csv(HISTORY / "fresh_paired_summary.csv")
    columns = ["seed", "split", "arm"]
    values = list(systems.columns[6:])
    estimates = origins.groupby(columns)[values].mean()
    archived = systems.set_index(columns)[values].sort_index()
    np.testing.assert_allclose(estimates, archived, atol=1e-12, rtol=0)
    groups = origins.set_index(columns + ["origin"]).sort_index()
    for row in pairs.itertuples():
        diff = groups.loc[row.seed, row.split, row.parent] - groups.loc[row.seed, row.split, row.child]
        for name in (*METRICS, "omission", "coefficient_error"):
            np.testing.assert_allclose(diff[name].mean(), getattr(row, name + "_reduction"), atol=1e-12, rtol=0)
    fresh = origins.query("split == 'fresh'").pivot(index=["origin","seed"], columns="arm", values="gated_mse")
    for row in summary.itertuples():
        delta = (fresh[row.parent] - fresh[row.child]).groupby("origin").mean()
        assert len(delta) == row.n_distinct_samples == 768
        np.testing.assert_allclose([delta.mean(), delta.sem()], [row.mean_reduction, row.paired_sample_se], atol=1e-12, rtol=0)
    lineage = read(HISTORY / "lineage.json")
    curves = pd.read_csv(HISTORY / "training_curves.csv")
    receipts = pd.read_csv(HISTORY / "training_receipts.csv")
    for item in lineage["artifacts"]:
        path = Path(item["path"])
        assert sha(path) == item["sha"]
        p = Plugin.load(path)
        assert p.selection["id"] == item["selection"] and p.dependency_id() == item["dependency"]
        if item["arm"] in ("fixed", "rotated"):
            s = read(path.with_name("selection.json"))
            best = path.with_name("best.pt")
            rec = load_best(best)["training"]
            trace = curves[(curves.seed == item["seed"]) & (curves.arm == item["arm"])]
            row = receipts[(receipts.seed == item["seed"]) & (receipts.arm == item["arm"])].iloc[0]
            assert rec["initial_shared"] == row.initial_shared and rec["batch_order"] == row.batch_order
            assert s["best_sha"] == read(path.with_name("receipt.json"))["best_sha"] == sha(best)
            assert s["selected_sha"] == sha(path) and s["selection"] == p.selection
            assert rec["steps"] == 2400 and rec["sources"]["protocol_sha"] == sha(HISTORY / "protocol.md")
            assert list(trace.epoch) == list(range(101)) and rec["best_epoch"] == trace.iloc[trace.select_raw_mse.argmin()].epoch
            np.testing.assert_allclose(trace.select_raw_mse, [r["select_raw_mse"] for r in rec["trace"]], atol=1e-12)
    old_seeds = []
    for path in Path(".").rglob("*"):
        if (path.is_file() and path.name in ("manifest.json","protocol.md") and OUT not in path.parents):
            assert str(FRESH) not in path.read_text(encoding="utf-8-sig"), str(path)
            old_seeds.append(path.as_posix())
    report = dict(baseline=BASE, archive_manifest_sha=sha(HISTORY / "manifest.json"),
                  source_files_verified=len(manifest["sources"]), archive_files_verified=len(manifest["files"]),
                  archive_protocol_sha=sha(HISTORY / "protocol.md"), checked_protocols_manifests=sorted(old_seeds),
                  archived_models=lineage["artifacts"], replayed_system_rows=len(archived), replayed_pairs=len(pairs),
                  replayed_fresh_summary=summary.to_dict("records"), observed_means=fresh.mean().to_dict())
    write(OUT / "source_audit.json", report)
    config = dict(protocol_sha=sha(OUT / "protocol.md"), baseline=BASE, seeds=list(SEEDS), fresh_seed=FRESH,
                  arms=ARMS, horizon=16, rank=8, max_components=8, cap=1, optimizer="AdamW",
                  lr=.001, weight_decay=.0001, betas=[.9,.999], eps=1e-8, batch=64, epochs=100,
                  init_offset=6000, order_offset=6100, train_rotations=False, dtype="float32",
                  python=platform.python_version(), os=platform.platform(), torch=str(torch.__version__),
                  cuda=torch.version.cuda, device=torch.cuda.get_device_name() if torch.cuda.is_available() else "CPU",
                  history_hardware=manifest["hardware"], history_torch=manifest["torch"])
    config_path = OUT / "resolved_configs.json"
    if config_path.exists():
        assert read(config_path) == {**config, "arms":list(ARMS)}
    else:
        write(config_path, config)
    print(report["observed_means"], flush=True)


if __name__ == "__main__":
    audit()

