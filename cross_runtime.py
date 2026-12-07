"""Single-stream deployment on the task's own sample clock and channel schema.

An origin is the first future sample index. Pass the same integer tick convention
used by the saved fold. Settle available complete observations before forecasting.
"""
from numbers import Integral
from pathlib import Path

import numpy as np
import torch

import cross_heads
import online_policy as policy
from cal_runtime import Maps
from gain_runtime import bundle_from, digest, order, read_plans
from online_runtime import ONLINE, Predictor as MonthlyPredictor, _weight

VERSION = "cross-online-v1"


def _tick(value):
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise ValueError("Expected an integer sample tick")
    return int(value)


class Predictor(MonthlyPredictor):
    """Reuse the original maturity check and atomic state writer for any task."""

    def __init__(self, folder, arm, device):
        m = read_plans(folder)
        if m.get("version") != VERSION or m.get("actions") != list(cross_heads.NAMES):
            raise ValueError("Incompatible cross-task model version or action order")
        if m.get("online_config") != policy.CONFIG:
            raise ValueError("Different online policy configuration")
        self.source, self.mode = ONLINE.get(arm, (arm, None))
        if self.source not in m["plans"]:
            raise ValueError(f"Unknown policy {arm}")
        self.channels = tuple(m["channels"])
        self.history = _tick(m["history"])
        count = len(self.channels)
        plans = m["plans"][self.source]
        if not count or len(set(self.channels)) != count or len(plans) != count:
            raise ValueError("Invalid channel schema")
        self.start, self.end = _tick(m["start"]), _tick(m["end"])
        if self.start >= self.end:
            raise ValueError("Empty forecast interval")
        self.identity = (VERSION, digest(Path(folder)/"plans.json.gz"), arm,
                         policy.H, policy.HALF_LIFE)
        self.task, self.fold, self.seed, self.base = m["task"], m["fold"], m["seed"], m["base"]
        self.device = device
        self.maps = Maps({self.source: plans}, device)
        weights = bundle_from(folder, m)
        if (weights.get("history"), weights.get("channels")) != (self.history, count):
            raise ValueError("Manifest dimensions disagree with saved weights")
        self.experts = cross_heads.load(weights, device)
        self.owner = self.maps.owner[0]
        if self.mode and (self.owner[:, :8, None] == self.owner[:, None, 8:]).any():
            raise ValueError("Mixed online and fixed frequency group")
        self.low_owner = self.owner[:, :8].cpu().numpy()
        self.action = self.maps.selected_action[0, :, :8].cpu().numpy()
        self.prior = self.maps.alpha[0, :, :8].cpu().numpy()
        self.low_basis = self.maps.dct[:, :8] @ self.maps.q[0]
        self.clock = self.start
        self.last = None
        self.mass = 0.
        self.cross = np.zeros_like(self.prior)
        self.power = np.zeros_like(self.prior)
        self.pending = {}

    def _matrix(self, value, length, ids):
        x = torch.as_tensor(value, device=self.device)
        shape = (length, len(self.channels))
        if x.shape == (1, *shape):
            x = x[0]
        if x.shape != shape or not x.is_floating_point() or not torch.isfinite(x).all():
            raise ValueError(f"Expected one finite floating-point window of shape {shape}")
        return x[:, order(self.channels, ids)]

    def _advance(self, tick):
        if not self.start <= tick < self.end or tick < self.clock or tick == self.last:
            raise ValueError("Outside saved interval, backdated event or duplicate prediction tick")
        w = _weight(tick-self.clock)
        return w*self.mass, w*self.cross, w*self.power

    @torch.inference_mode()
    def predict(self, tick, X, B, channel_ids, target_ids, return_aux=False):
        tick = _tick(tick)
        mass, cross, power = self._advance(tick)
        target_ids = tuple(target_ids)
        x = self._matrix(X, self.history, channel_ids)
        b = self._matrix(B, policy.H, target_ids).double()
        rev = order(target_ids, self.channels)
        raw = self.maps.raw_coefficients(self.experts(x[None], b[None]))[0, 0]
        alpha = self.maps.alpha[0].clone()
        if self.mode:
            live = policy.strengths(self.prior, self.action, cross, power, mass, self.mode)
            alpha[:, :8] = torch.as_tensor(live, device=self.device)
        final = raw * alpha
        prediction = (b + self.maps.synthesize(final[None, None])[0, 0].T)[None, :, rev]
        if not torch.isfinite(prediction).all():
            raise ValueError("Nonfinite prediction")
        if return_aux:
            groups = torch.arange(int(self.owner.max())+1, device=self.device)
            mask = self.owner[None] == groups[:, None, None]
            parts = self.maps.synthesize((final*mask)[:, None])[:, 0].mT
            aux = dict(prediction=prediction, base_prediction=b[None, :, rev],
                       raw_coefficients=raw.T[None, :, rev], final_coefficients=final.T[None, :, rev],
                       component_predictions=parts[None, :, :, rev], owner=self.owner[rev],
                       alpha=alpha[rev], prior=self.maps.alpha[0, rev],
                       cross=torch.as_tensor(cross[rev], device=self.device),
                       power=torch.as_tensor(power[rev], device=self.device), mass=mass)
        if self.mode:
            self.pending[tick] = (raw[:, :8].cpu().clone(), b.cpu().clone())
        self.mass, self.cross, self.power = mass, cross, power
        self.clock = self.last = tick
        return aux if return_aux else prediction

    @torch.inference_mode()
    def settle(self, tick_of_forecast, Y, target_ids, available_at):
        """Update from one mature residual, discounting delayed labels by their age."""
        t, now = _tick(tick_of_forecast), _tick(available_at)
        mass, cross, power = self._arrival(t, now)
        y = self._matrix(Y, policy.H, target_ids).double()
        raw, b = self.pending[t]
        target = ((y-b.to(self.device)).T[:, None] @ self.low_basis)[:, 0].cpu().numpy()
        w = _weight(now-t-policy.H) / policy.H
        self.mass = mass + w
        self.cross = cross + w*policy.group_sum(raw.numpy()*target, self.low_owner)
        self.power = power + w*policy.group_sum(raw.numpy()**2, self.low_owner)
        self.clock = now
        del self.pending[t]

    def load_state(self, path):
        """Restore on a new predictor with the exact same manifest and policy."""
        if self.last is not None:
            raise ValueError("Resume on a fresh predictor")
        r = torch.load(path, map_location="cpu", weights_only=True)
        if r.get("identity") != self.identity:
            raise ValueError("State is for a different task, checkpoint or policy")
        now, last = _tick(r["clock"]), r["last"]
        mass = float(r["mass"])
        if not self.start <= now < self.end or not np.isfinite(mass) or mass < 0.:
            raise ValueError("Invalid stream time or mass")
        if last is not None and not self.start <= _tick(last) <= now:
            raise ValueError("Invalid forecast time")
        for name in ("cross", "power"):
            v = r[name]
            if v.dtype != torch.double or v.shape != self.prior.shape or not torch.isfinite(v).all():
                raise ValueError("Invalid stream statistic")
        if (r["power"] < 0).any():
            raise ValueError("Invalid power")
        for t, (raw, b) in r["pending"].items():
            if last is None or not self.start <= _tick(t) <= last:
                raise ValueError("Invalid pending forecast time")
            for value, shape in ((raw, self.prior.shape), (b, (policy.H, len(self.channels)))):
                if value.dtype != torch.double or value.shape != shape or not torch.isfinite(value).all():
                    raise ValueError("Invalid pending forecast")
        self.clock, self.last, self.mass = now, last, mass
        self.cross, self.power = r["cross"].numpy(), r["power"].numpy()
        self.pending = r["pending"]
        return self


def load_predictor(folder, arm="online_ridge", device="cpu"):
    return Predictor(folder, arm, device)
