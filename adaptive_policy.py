"""Choose a partition and readouts by routed state. Gate on a later, disjoint week."""
import copy
import math

import numpy as np
import torch

from oci_net import Geometry

# Ordered by tie preference within each family. The shared MLP is a separate
# fixed control; the same-vs-matched comparison always uses the private pool.
POOLS = {
    "union": ("union", "union_linear", "union_tcn"),
    "owner": ("private", "linear_pair", "tcn_pair"),
    "atomic": ("atomic", "atomic_linear", "atomic_tcn"),
}
GROUPING = {model: family for family, pool in POOLS.items() for model in pool}
GROUPING["shared"] = "owner"
FIXED = tuple(GROUPING)
CANDIDATES = FIXED
POLICIES = FIXED + ("owner_same", "owner_match", "adaptive_same", "adaptive_match")
WEEK_TICKS = 7 * 24 * 6


def group_geometry(g, name):
    """Change column ownership only. Keep the complete ordered joint basis."""
    grouping = GROUPING.get(name, name)
    if grouping == "owner":
        return g
    if grouping == "union":
        return Geometry(g.basis, g.owner.clamp(max=0), 1, g.state)
    if grouping == "atomic":
        width = g.owner.size(1)
        labels = torch.arange(width, device=g.owner.device).expand_as(g.owner)
        return Geometry(g.basis, labels.masked_fill(g.owner < 0, -1), width, g.state)
    raise ValueError(f"Unknown grouping or expert: {name}")


def _array(x):
    if torch.is_tensor(x):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def _validate(g, gains):
    state = _array(g.state)
    owner = _array(g.owner)
    if state.shape != (len(owner),) or state.dtype.kind not in "iu":
        raise ValueError("Expected one integer route per origin")
    scores = {}
    for name in FIXED:
        data = _array(gains[name]).astype(np.float64, copy=False)
        if data.shape != owner.shape or not np.isfinite(data[owner >= 0]).all():
            raise ValueError(f"Invalid per-column gains for {name}")
        scores[name] = np.where(owner >= 0, data, 0.)
    return state, owner, scores


def _choose(name, state_owners, means, fallback):
    """Sum column gains within groups. Equal weight is given to each origin."""
    columns = np.arange(len(state_owners))
    valid = state_owners >= 0
    if name in FIXED or means is None:
        candidates = [GROUPING[fallback]]
    else:
        candidates = list(POOLS) if name.startswith("adaptive") else ["owner"]
    alternatives = []
    for grouping in candidates:
        labels = {"union": np.zeros_like(columns), "owner": state_owners, "atomic": columns}[grouping]
        masks = {str(k): valid & (labels == k) for k in np.unique(labels[valid])}
        pool = (fallback,) if name in FIXED or means is None else POOLS[grouping]
        if means is not None and name.endswith("_same"):
            # Same model for every group within a state, selected on total risk.
            pool = (max(pool, key=lambda expert: means[expert][valid].sum()),)
        choices = {}
        for key, mask in masks.items():
            scores = {expert: float(means[expert][mask].sum()) for expert in pool} if means is not None else {}
            expert = max(scores, key=scores.get) if scores else fallback
            choices[key] = dict(expert=expert, select_gain=scores.get(expert))
        gain = math.fsum(c["select_gain"] or 0. for c in choices.values())
        preference = sum(POOLS[grouping].index(c["expert"]) for c in choices.values()
                         if c["expert"] in POOLS[grouping])
        alternatives.append((gain, -len(choices), -preference, grouping, choices, masks))
    best = max(a[0] for a in alternatives)
    tied = [a for a in alternatives if math.isclose(a[0], best, rel_tol=1e-12, abs_tol=1e-15)]
    _, _, _, grouping, choices, masks = max(tied, key=lambda x: x[1:3])
    return grouping, choices, masks


def _gate(origins, gains, edges, horizon):
    periods = []
    total, used = 0., 0
    for start, stop in zip(edges, edges[1:]):
        retained = gains[(origins >= start) & (origins + horizon <= stop)]
        n = len(retained)
        total += float(retained.sum())
        used += n
        periods.append(dict(start=start, stop=stop, n=n, gain=float(retained.mean()) if n else None))
    positive = sum((period["gain"] or 0.) > 0 for period in periods)
    enabled = positive >= 3 and total > 0 and (periods[-1]["gain"] or 0.) > 0
    return dict(enabled=bool(enabled), positive_periods=positive, n=used, pooled_gain=total/used if used else None,
                periods=periods)


def choose_policies(g_select, gains_select, g_gate, gains_gate, gate_origins, gate_start):
    """Return JSON-safe plans from two chronological, out-of-training samples.

    gate_start and gate_origins are integer station-clock 10-minute ticks. Each
    interval spans exactly 252 ticks even if the state is absent or gaps exist.
    No gate-period gains affect the selected architecture, weights or grouping.
    """
    train_state, train_owner, select = _validate(g_select, gains_select)
    gate_state, gate_owner, calibration = _validate(g_gate, gains_gate)
    origins = _array(gate_origins)
    h = g_gate.basis.size(1)
    edges = [int(gate_start) + WEEK_TICKS*i//4 for i in range(5)]
    if (origins.shape != gate_state.shape or origins.dtype.kind not in "iu"
            or np.any(np.diff(origins) <= 0) or np.any(origins < edges[0]) or np.any(origins+h > edges[-1])):
        raise ValueError("Gate timestamps must be ordered and wholly inside the calibration week")
    if train_owner.shape[1] != gate_owner.shape[1] or g_select.basis.size(1) != h:
        raise ValueError("Incompatible bank dimensions")

    plans = {}
    for name in POLICIES:
        fallback = name if name in FIXED else ("private" if name.startswith("owner") else "union")
        plan = dict(name=name, gated=False, fallback=fallback, states={})
        for state in np.union1d(train_state, gate_state):
            s = train_state == state
            v = gate_state == state
            owners = np.concatenate((train_owner[s], gate_owner[v]))
            if not np.all(owners == owners[0]):
                raise ValueError("Expected fixed geometry ownership within each routed state")
            means = {k: a[s].mean(0) for k, a in select.items()} if s.any() else None
            family, groups, masks = _choose(name, owners[0], means, fallback)
            for key, choice in groups.items():
                gain = calibration[choice["expert"]][v][:, masks[key]].sum(1)
                choice.update(enabled=True, gate=_gate(origins[v], gain, edges, h))
            plan["states"][str(state)] = dict(grouping=family, groups=groups, select_n=int(s.sum()))
        plans[name] = plan
        gated = copy.deepcopy(plan)
        gated["gated"] = True
        for entry in gated["states"].values():
            for choice in entry["groups"].values():
                choice["enabled"] = choice["gate"]["enabled"]
        plans[name+"_gate"] = gated
    return plans


def _routes(plan, g):
    for state in torch.unique(g.state).tolist():
        entry = plan["states"].get(str(state))
        family = entry["grouping"] if entry is not None else GROUPING[plan["fallback"]]
        yield g.state == state, entry, family


def policy_geometry(plan, g):
    """Return selected column ownership, including groups disabled by the gate."""
    owner = torch.full_like(g.owner, -1)
    slots = 0
    for rows, _, family in _routes(plan, g):
        geo = group_geometry(g, family)
        owner[rows] = geo.owner[rows]
        slots = max(slots, geo.slots)
    return Geometry(g.basis, owner, slots, g.state)


def required_experts(plan, g):
    result = set()
    for _, entry, _ in _routes(plan, g):
        if entry is None:
            if not plan["gated"]:
                result.add(plan["fallback"])
            continue
        result.update(c["expert"] for c in entry["groups"].values() if c["enabled"])
    return result


def apply_policy(plan, g, coefficients):
    """Gather actual coefficients; an all-off caller may bypass prediction and return B."""
    if not coefficients:
        raise ValueError("Supply at least one [N,R,C] tensor to specify target shape, or directly return B when all off")
    result = torch.zeros_like(next(iter(coefficients.values())))
    if result.ndim != 3 or result.shape[:2] != g.owner.shape:
        raise ValueError("Expected aligned [N,R,C] coefficients")
    for rows, entry, family in _routes(plan, g):
        if entry is None:
            if not plan["gated"]:
                mask = rows[:, None] & (g.owner >= 0)
                result[mask] = coefficients[plan["fallback"]][mask]
            continue
        owner = group_geometry(g, family).owner
        for key, choice in entry["groups"].items():
            if choice["enabled"]:
                mask = rows[:, None] & (owner == int(key))
                result[mask] = coefficients[choice["expert"]][mask]
    return result
