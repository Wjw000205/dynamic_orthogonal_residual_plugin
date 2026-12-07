"""Fixed DCT groups, paired expert selection and delayed signed calibration.

One multiplier is used for the whole group, including a group crossing the
middle band. All gains stored in the plan are sums across that group's columns,
averaged over origins. They are selection diagnostics, not evaluation scores.
"""
import numpy as np

from k_policy import layout, moments
from online_policy import H, HALF_LIFE, settled

VERSION = "direction-v1"
ARMS = ("guard", "rematch", "full")
MID = slice(8, 32)
CONFIG = dict(version=VERSION, horizon=H, middle=[MID.start, MID.stop],
              decay=.8, direction_penalty=.35, margin_penalty=.5,
              prior_mass=1.5, half_life=HALF_LIFE, min_energy=1e-18,
              score_periods=[2, 3], require_both=True)


def _ratio(c, v):
    c, v = np.broadcast_arrays(c, v)
    return np.clip(np.divide(c, v, out=np.zeros(c.shape), where=v > CONFIG["min_energy"]), 0., 1.)


def _lower(values, weights, penalty):
    """A downside penalty across periods, not a confidence bound."""
    mean = np.average(values, axis=0, weights=weights)
    downside = np.minimum(values - mean, 0.)
    return mean - penalty * np.sqrt(np.average(downside**2, axis=0, weights=weights))


def _prior(c, v, w):
    if not np.any(w):
        return np.zeros(c.shape[1:]), np.zeros(v.shape[1:])
    return _lower(c, w, CONFIG["direction_penalty"]), np.average(v, axis=0, weights=w)


def _forward(c, v, w):
    """For each fixed candidate, freeze the scale before observing p2 or p3."""
    scales, gains, valid = [], [], []
    for i in CONFIG["score_periods"]:
        a = _ratio(*_prior(c[:i], v[:i], w[:i]))
        scales.append(a)
        gains.append(a * (2*c[i] - a*v[i]))
        valid.append(bool(w[i] > 0 and np.any(w[:i])))
    return np.stack(scales), np.stack(gains), valid


def _check(pred, target, channels):
    if (pred.shape != (len(target), channels, 8, H) or
            target.shape != (len(target), channels, H)):
        raise ValueError("Expected [origin,channel,8,96] and aligned DCT targets")


def _period(pred, target, owner):
    """Compute all seven original and all seven fixed composite trajectories.

    Composite j keeps expert j outside [8,32) and uses expert 7 inside it.
    Computing each composite before selecting a fallback avoids fitting any
    held-period scale using the labels from that period.
    """
    _check(pred, target, len(owner))
    starts = np.r_[0, np.flatnonzero(np.diff(owner.ravel())) + 1]
    if not len(target):
        return np.zeros((2, len(starts), 14))
    cross = np.einsum("nceh,nch->ech", pred, target, dtype=np.float64) / len(target)
    power = np.einsum("nceh,nceh->ech", pred, pred, dtype=np.float64) / len(target)
    vals = np.stack((cross, power))
    if not np.isfinite(vals).all() or np.any(power[0]):
        raise ValueError("Nonfinite calibration or nonzero off expert")
    both = np.tile(vals[:, :7], (1, 2, 1, 1))
    both[:, 7:, :, MID] = vals[:, 7:8, :, MID]
    return np.add.reduceat(both.reshape(2, 14, -1), starts, axis=2).transpose(0, 2, 1)


def _choose(gains, weights, valid, old, candidates):
    """Paired risk over the same two future blocks for every expert family."""
    ix = np.arange(len(old))
    if not all(valid):
        return old.copy(), np.zeros_like(gains[0])
    diff = gains - gains[:, ix, old, None]
    margin = _lower(diff, weights, CONFIG["margin_penalty"])
    score = _lower(gains, weights, CONFIG["margin_penalty"])
    ok = (margin > 0) & (score > 0) & (diff[-1] >= 0)
    ranked = np.where(ok & candidates, margin, -np.inf)
    return np.where(np.isfinite(ranked.max(1)), ranked.argmax(1), old), margin


def fit(old, periods):
    """Use the archived partition and actions, plus ordered (pred,target) p0..p3.

    The caller verifies label availability and the disjoint time boundaries.
    Calibration blocks can be empty. A group with no eligible challenger
    retains its original action and can still exit through a zero multiplier.
    """
    if len(periods) != 4:
        raise ValueError("Expected four calibration periods")
    groups, owner = layout(old)
    initial = np.asarray([g["action"] for g in groups], dtype=int)
    if np.any((initial < 0) | (initial >= 7)):
        raise ValueError("Expected archived expert IDs 0..6")
    n = np.array([len(y) for _, y in periods])
    w = np.minimum(1., n / H) * CONFIG["decay"]**np.arange(3, -1, -1)
    stats = np.stack([_period(p, y, owner) for p, y in periods])
    cross, power = stats[:, 0], stats[:, 1]
    d, e = _prior(cross, power, w)
    alpha = _ratio(d, e)
    scales, gains, valid = _forward(cross, power, w)
    ids = np.arange(14)
    matched, margins = _choose(gains, w[2:], valid, initial, ids < 7)
    mid = np.zeros(len(groups), dtype=bool)
    mid[owner[:, MID]] = True
    composite = (ids == matched[:, None] + 7) & mid[:, None]
    full, extra = _choose(gains, w[2:], valid, matched, composite)
    plans = {}
    for arm, selected in zip(ARMS, (initial, matched, full)):
        channels = []
        i = 0
        for t in old:
            selected_groups = []
            for g in t["groups"]:
                j = int(selected[i])
                row = dict(cols=list(map(int, g["cols"])), action=min(j, 7), fallback=j % 7,
                           original_action=int(initial[i]), direction=float(d[i, j]),
                           energy=float(e[i, j]), alpha=float(alpha[i, j]),
                           valid=valid, forward_scale=scales[:, i, j].tolist(),
                           forward_gain=gains[:, i, j].tolist())
                if arm == "rematch":
                    row.update(margin=margins[i, :7].tolist(),
                               candidate_gain=gains[:, i, :7].tolist())
                if arm == "full" and mid[i]:
                    k = matched[i] + 7
                    row.update(middle_margin=float(extra[i, k]),
                               middle_gain=gains[:, i, k].tolist())
                selected_groups.append(row)
                i += 1
            channels.append(dict(groups=selected_groups))
        plans[arm] = channels
    return plans


def gather(pred, plan):
    """Raw chosen DCT coefficients, with a middle-only substitution when selected."""
    groups, owner = layout(plan)
    actions = np.array([g["action"] for g in groups])
    fallback = np.array([g["fallback"] for g in groups])
    if (np.any((actions < 0) | (actions > 7)) or
            np.any((fallback < 0) | (fallback > 6))):
        raise ValueError("Invalid expert or fallback")
    middle = (np.arange(H) >= MID.start) & (np.arange(H) < MID.stop)
    cols = actions[owner]
    cols = np.where((cols == 7) & ~middle, fallback[owner], cols)
    return np.take_along_axis(pred, cols[None, :, None, :], axis=2)[:, :, 0]


def strengths(plan, cross, power):
    """Combine signed priors with already settled discounted sufficient statistics."""
    groups, _ = layout(plan)
    d = np.array([g["direction"] for g in groups])
    e = np.array([g["energy"] for g in groups])
    active = np.array([g["action"] != 0 for g in groups])
    if (not np.isfinite(d).all() or not np.isfinite(e).all() or np.any(e < 0)
            or not np.isfinite(cross).all() or not np.isfinite(power).all() or np.any(power < 0)):
        raise ValueError("Invalid group evidence")
    mass = CONFIG["prior_mass"]
    return np.where(active, _ratio(mass*d + cross, mass*e + power), 0.)


def replay(plan, ticks, pred, target):
    """Chronological replay. Only labels with issue tick + H <= now affect scales."""
    _check(pred, target, len(plan))
    _, owner = layout(plan)
    q = gather(pred, plan)
    cross, power = moments(q, target, owner)
    scale = strengths(plan, settled(ticks, cross), settled(ticks, power))
    q *= scale[:, owner]
    return q, scale
