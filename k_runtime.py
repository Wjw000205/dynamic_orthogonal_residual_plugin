"""Single-origin inference with one action and feedback choice per DCT interval.

The state is local to one trained block and one chronological stream. Labels
are supplied separately after the complete forecast has matured.
"""
from pathlib import Path

import numpy as np
import torch

import cross_heads
import online_policy as policy
from cross_runtime import Predictor as ClockedPredictor, _tick
from gain_runtime import bundle_from, digest, order, read_plans
from online_runtime import _weight
from orthogonal_bands import cosine_basis

VERSION = "stable-k-v1"


def compile_groups(plans):
    """Represent each scalar group attribute on its columns, without dropping off slots."""
    shape = len(plans), policy.H
    owner = np.empty(shape, dtype=np.int64)
    action = np.empty_like(owner)
    prior = np.empty(shape, dtype=np.float64)
    online = np.empty(shape, dtype=bool)
    for c, target in enumerate(plans):
        start = 0
        for k, g in enumerate(target["groups"]):
            cols, j, a, update = g["cols"], g["action"], g["alpha"], g["online"]
            end = start + len(cols)
            if (not cols or end > policy.H or any(type(i) is not int for i in cols)
                    or cols != list(range(start, end))):
                raise ValueError("Expected ordered nonempty DCT intervals")
            if (type(j) is not int or not 0 <= j < len(cross_heads.NAMES)
                    or type(a) not in (float, int) or not 0. <= a <= 1.
                    or type(update) is not bool or (j == 0 and (a != 0. or update))):
                raise ValueError("Invalid group action, prior or feedback flag")
            owner[c, start:end] = k
            action[c, start:end] = j
            prior[c, start:end] = a
            online[c, start:end] = update and j != 0
            start = end
        if start != policy.H:
            raise ValueError("Every target must cover the full DCT frame")
    return owner, action, prior, online


class Predictor(ClockedPredictor):
    """Share validated event ordering, delayed arrivals and state I/O with cross_runtime."""

    def __init__(self, folder, arm, device):
        m = read_plans(folder)
        if m.get("version") != VERSION or m.get("actions") != list(cross_heads.NAMES):
            raise ValueError("Incompatible variable-K version or expert order")
        if m.get("online_config") != policy.CONFIG:
            raise ValueError("Different online policy configuration")
        if arm not in m.get("plans", {}):
            raise ValueError(f"Unknown policy {arm}")
        self.source = arm
        self.task, self.fold, self.seed = m["task"], m["fold"], m["seed"]
        self.base = m["base"]
        self.channels = tuple(m["channels"])
        self.history = _tick(m["history"])
        plans = m["plans"][arm]
        count = len(self.channels)
        if not count or len(set(self.channels)) != count or len(plans) != count:
            raise ValueError("Invalid target schema")
        self.start, self.end = _tick(m["start"]), _tick(m["end"])
        if self.start >= self.end:
            raise ValueError("Empty forecast interval")
        self.identity = (VERSION, digest(Path(folder)/"plans.json.gz"), arm, policy.H,
                         policy.HALF_LIFE, tuple(policy.PRIOR["family"]), policy.CONFIG["min_power"])
        self.device = device
        owner, self.action, self.prior, self.online = compile_groups(plans)
        self.tracks_feedback = bool(self.online.any())
        self.owner = torch.as_tensor(owner, device=device)
        self.choice = torch.as_tensor(self.action, device=device)
        self.update = torch.as_tensor(self.online, device=device)
        self.dct = cosine_basis(policy.H, device=device)
        self.K = self.owner[:, -1] + 1
        self.slots = torch.arange(int(self.K.max()), device=device)
        self.mask = self.owner[None] == self.slots[:, None, None]
        self.ranks = self.mask.sum(dim=2).T
        # Sum each interval once. Broadcasting the result back to its columns
        # keeps saved statistics compatible with the existing state loader.
        self.starts = [np.r_[0, np.flatnonzero(np.diff(row)) + 1] for row in owner]
        self.labels = owner
        weights = bundle_from(folder, m)
        if (weights.get("history"), weights.get("channels")) != (self.history, count):
            raise ValueError("Manifest dimensions disagree with saved weights")
        self.experts = cross_heads.load(weights, device)
        self.clock = self.start
        self.last = None
        self.mass = 0.
        self.cross = np.zeros_like(self.prior)
        self.power = np.zeros_like(self.prior)
        self.pending = {}

    def _pool(self, values):
        return np.stack([np.add.reduceat(row, starts)[labels]
                         for row, starts, labels in zip(values, self.starts, self.labels)])

    @torch.inference_mode()
    def predict(self, tick, X, B, channel_ids, target_ids, return_aux=False):
        tick = _tick(tick)
        mass, cross, power = self._advance(tick)
        target_ids = tuple(target_ids)
        x = self._matrix(X, self.history, channel_ids)
        b = self._matrix(B, policy.H, target_ids).double()
        rev = order(target_ids, self.channels)
        experts = self.experts(x[None], b[None])[0]
        raw = experts.gather(1, self.choice[:, None, :]).squeeze(1)
        live = policy.strengths(self.prior, self.action, cross, power, mass, "family")
        alpha = torch.as_tensor(np.where(self.online, live, self.prior), device=self.device)
        final = raw * alpha
        prediction = (b + (final @ self.dct.T).T)[None, :, rev]
        if not torch.isfinite(prediction).all():
            raise ValueError("Nonfinite prediction")
        if return_aux:
            parts = ((final * self.mask) @ self.dct.T).mT
            group_alpha = (alpha * self.mask).amax(2).T
            aux = dict(prediction=prediction, base_prediction=b[None, :, rev],
                       raw_coefficients=raw.T[None, :, rev], final_coefficients=final.T[None, :, rev],
                       component_predictions=parts[None, :, :, rev], owner=self.owner[rev],
                       alpha=alpha[rev], prior=torch.as_tensor(self.prior[rev], device=self.device),
                       online=self.update[rev], action=self.choice[rev], K=self.K[rev],
                       ranks=self.ranks[rev], valid=self.ranks[rev] > 0, group_alpha=group_alpha[rev],
                       enabled=group_alpha[rev] > 0,
                       cross=torch.as_tensor(cross[rev], device=self.device),
                       power=torch.as_tensor(power[rev], device=self.device), mass=mass)
        if self.tracks_feedback:
            self.pending[tick] = (raw.cpu().clone(), b.cpu().clone())
        self.mass, self.cross, self.power = mass, cross, power
        self.clock = self.last = tick
        return aux if return_aux else prediction

    @torch.inference_mode()
    def settle(self, tick_of_forecast, Y, target_ids, available_at):
        """Consume one complete target. Late feedback is discounted from nominal maturity."""
        t, now = _tick(tick_of_forecast), _tick(available_at)
        mass, cross, power = self._arrival(t, now)
        y = self._matrix(Y, policy.H, target_ids).double()
        raw, b = self.pending[t]
        target = ((y-b.to(self.device)).T @ self.dct).cpu().numpy()
        w = _weight(now-t-policy.H) / policy.H
        self.mass = mass + w
        self.cross = cross + w*self._pool(raw.numpy()*target)
        self.power = power + w*self._pool(raw.numpy()**2)
        self.clock = now
        del self.pending[t]


def load_predictor(folder, arm="adaptive", device="cpu"):
    return Predictor(folder, arm, device)
