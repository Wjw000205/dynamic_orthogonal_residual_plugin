"""Static deployment gate from a distinct, chronological calibration segment."""
import numpy as np


def _nonoverlap(origins, horizon):
    """Maximum count of nonoverlapping label windows, not an effective sample size."""
    count = 0
    next_origin = None
    for value in origins:
        origin = int(value)
        if next_origin is None or origin >= next_origin:
            count += 1
            next_origin = origin + horizon
    return count


def calibration_policy(origins, base_loss, corrected_loss, horizon):
    """Partition [first origin, last origin + H) into four contiguous time periods.

    Inputs are sorted forecast origins (integer time steps) and paired, per-origin
    mean squared errors. Each origin labels [origin, origin + H). Raw time is
    partitioned before filtering straddling windows. When the span is indivisible
    by four, period lengths differ by at most one time step.
    """
    origins = np.asarray(origins)
    base = np.asarray(base_loss, dtype=np.float64)
    corrected = np.asarray(corrected_loss, dtype=np.float64)
    if (isinstance(horizon, (bool, np.bool_)) or not isinstance(horizon, (int, np.integer))
            or horizon < 1):
        raise ValueError("horizon must be a positive integer")
    horizon = int(horizon)
    if (origins.ndim != 1 or not len(origins) or origins.dtype.kind not in "iu"
            or np.any(origins[1:] <= origins[:-1])):
        raise ValueError("origins must be strictly increasing integer time steps")
    if base.shape != origins.shape or corrected.shape != origins.shape:
        raise ValueError("one pair of MSEs per origin is required")
    if (not np.isfinite(base).all() or not np.isfinite(corrected).all()
            or (base < 0).any() or (corrected < 0).any()):
        raise ValueError("MSEs must be finite and nonnegative")

    start = int(origins[0])
    stop = int(origins[-1]) + horizon
    bounds = [start + (stop - start) * i // 4 for i in range(5)]
    gains = base - corrected
    retained = np.zeros(len(origins), dtype=bool)
    periods = []
    for lo, hi in zip(bounds[:-1], bounds[1:]):
        inside = (origins >= lo) & (origins <= hi - horizon)
        retained |= inside
        n = int(inside.sum())
        periods.append(dict(start=lo, stop=hi, n_origins=n,
                            n_nonoverlap=_nonoverlap(origins[inside], horizon),
                            base_mse=float(base[inside].mean()) if n else None,
                            corrected_mse=float(corrected[inside].mean()) if n else None,
                            gain=float(gains[inside].mean()) if n else None))
    positive = sum(p["gain"] is not None and p["gain"] > 0 for p in periods)
    n_used = int(retained.sum())
    pooled_gain = float(gains[retained].mean()) if n_used else None
    overall_gain = float(gains.mean())
    enabled = (all(p["n_origins"] for p in periods) and positive >= 3
               and pooled_gain > 0 and periods[-1]["gain"] > 0)
    return dict(enabled=enabled, mean_gate_enabled=overall_gain > 0,
                pooled_gain=pooled_gain, overall_gain=overall_gain,
                positive_periods=positive, periods=periods, n_origins=len(origins),
                n_used=n_used, n_cross_boundary=len(origins)-n_used,
                n_nonoverlap=_nonoverlap(origins[retained], horizon),
                horizon=horizon, start=start, stop=stop)
