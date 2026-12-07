"""Streaming inference for blend-k-v1. One forecast clock per instance."""
from pathlib import Path

import numpy as np
import torch

import cross_heads
import k_runtime
import online_policy as policy
from cross_runtime import _tick
from gain_runtime import bundle_from, digest, order, read_plans
from orthogonal_bands import cosine_basis

VERSION = "blend-k-v1"


def compile_groups(plans):
    """Broadcast group parameters to DCT columns. Ignore any historical hard flag."""
    shape = (len(plans), policy.H)
    owner = np.empty(shape, dtype=np.int64)
    action = np.empty_like(owner)
    prior = np.empty(shape)
    blend = np.empty(shape)
    for c, target in enumerate(plans):
        start = 0
        for k, g in enumerate(target["groups"]):
            cols, j = g["cols"], g["action"]
            a, w = g["alpha"], g.get("blend")
            end = start + len(cols)
            if (end > policy.H or not cols or any(type(i) is not int for i in cols)
                    or cols != list(range(start, end))):
                raise ValueError("Expected ordered, nonempty contiguous DCT intervals")
            if (type(j) is not int or not 0 <= j < len(cross_heads.NAMES)
                    or any(type(v) not in (float, int) or not 0. <= v <= 1. for v in (a, w))
                    or (j == 0 and (a != 0. or w != 0.))):
                raise ValueError("Invalid action, initial scale or blending weight")
            owner[c, start:end] = k
            action[c, start:end] = j
            prior[c, start:end] = a
            blend[c, start:end] = w
            start = end
        if start != policy.H:
            raise ValueError("Every target must cover the full DCT frame")
    return owner, action, prior, blend


class Predictor(k_runtime.Predictor):
    """Reuse delayed raw-coefficient settlement, event ordering and checkpointed state."""

    def __init__(self, folder, arm, device):
        m = read_plans(folder)
        if m.get("version") != VERSION or m.get("actions") != list(cross_heads.NAMES):
            raise ValueError("Incompatible blend version or expert order")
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
        self.labels, self.action, self.prior, self.blend = compile_groups(plans)
        self.tracks_feedback = bool(np.any(self.blend > 0.))
        self.owner = torch.as_tensor(self.labels, device=device)
        self.choice = torch.as_tensor(self.action, device=device)
        self.mix = torch.as_tensor(self.blend, device=device)
        self.dct = cosine_basis(policy.H, device=device)
        self.K = self.owner[:, -1] + 1
        self.slots = torch.arange(int(self.K.max()), device=device)
        self.mask = self.owner[None] == self.slots[:, None, None]
        self.ranks = self.mask.sum(dim=2).T
        self.starts = [np.r_[0, np.flatnonzero(np.diff(row))+1] for row in self.labels]
        weights = bundle_from(folder, m)
        if (weights.get("history"), weights.get("channels")) != (self.history, count):
            raise ValueError("Manifest dimensions disagree with saved weights")
        self.experts = cross_heads.load(weights, device)
        self.clock, self.last = self.start, None
        self.mass = 0.
        self.cross = np.zeros_like(self.prior)
        self.power = np.zeros_like(self.prior)
        self.pending = {}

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
        alpha = torch.as_tensor(self.prior + self.blend*(live-self.prior), device=self.device)
        final = raw * alpha
        prediction = (b + (final @ self.dct.T).T)[None, :, rev]
        if not torch.isfinite(prediction).all():
            raise ValueError("Nonfinite prediction")
        if return_aux:
            parts = ((final*self.mask) @ self.dct.T).mT
            group_alpha = (alpha*self.mask).amax(2).T
            group_blend = (self.mix*self.mask).amax(2).T
            aux = dict(prediction=prediction, base_prediction=b[None, :, rev],
                       raw_coefficients=raw.T[None, :, rev], final_coefficients=final.T[None, :, rev],
                       component_predictions=parts[None, :, :, rev], owner=self.owner[rev],
                       alpha=alpha[rev], prior=torch.as_tensor(self.prior[rev], device=self.device),
                       live_alpha=torch.as_tensor(live[rev], device=self.device), blend=self.mix[rev],
                       action=self.choice[rev], K=self.K[rev], ranks=self.ranks[rev],
                       valid=self.ranks[rev] > 0, group_alpha=group_alpha[rev],
                       group_blend=group_blend[rev], enabled=group_alpha[rev] > 0,
                       cross=torch.as_tensor(cross[rev], device=self.device),
                       power=torch.as_tensor(power[rev], device=self.device), mass=mass)
        if self.tracks_feedback:
            self.pending[tick] = (raw.cpu().clone(), b.cpu().clone())
        self.mass, self.cross, self.power = mass, cross, power
        self.clock = self.last = tick
        return aux if return_aux else prediction


def load_predictor(folder, arm="blend", device="cpu"):
    """Load one frozen block. Supply channel IDs and observations at event time."""
    return Predictor(folder, arm, device)
