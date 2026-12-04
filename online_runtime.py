"""Single-stream inference. Ticks are UTC Unix seconds divided by 600.

At each tick, settle observations available by that tick before predicting.
A forecast tick denotes its first future slot. No partial windows are used.
"""
from numbers import Integral
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch

import gain_heads
import online_policy as policy
from cal_runtime import Maps
from gain_runtime import bundle_from, digest, order, read_plans

VERSION = "gain-online-v4"
ONLINE = {
    "online": ("cal", "family"),
    "online_ridge": ("cal_ridge", "family"),
    "pooled": ("cal", "pooled"),
    "slow": ("cal", "slow"),
    "fast": ("cal", "fast"),
    "online_constant": ("ridge_constant", "family"),
}


def _tick(value):
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise ValueError("Expected an integer 10-minute tick")
    return int(value)


def _matrix(value, length, device):
    x = torch.as_tensor(value, device=device)
    if x.shape == (1, length, 21):
        x = x[0]
    if x.shape != (length, 21) or not x.is_floating_point() or not torch.isfinite(x).all():
        raise ValueError(f"Expected one finite [{length},21] floating-point window")
    return x


def _weight(age):
    return 2. ** (-age / policy.HALF_LIFE)


class Predictor:
    def __init__(self, folder, arm, device):
        m = read_plans(folder)
        if m.get("version") != VERSION or m.get("actions") != list(gain_heads.NAMES):
            raise ValueError("Incompatible online version or action order")
        if "online_config" in m and m["online_config"] != policy.CONFIG:
            raise ValueError("Different online policy configuration")
        self.source, self.mode = ONLINE.get(arm, (arm, None))
        if self.source not in m["plans"]:
            raise ValueError(f"Unknown policy {arm}")
        self.channels = tuple(m["channels"])
        plans = m["plans"][self.source]
        if len(self.channels) != 21 or len(set(self.channels)) != 21 or len(plans) != 21:
            raise ValueError("Invalid target schema")
        month = np.datetime64(m["fold"], "M")
        self.start, self.end = [int(v.astype("datetime64[s]").astype("int64")) // 600
                                for v in (month, month + 1)]
        self.identity = (VERSION, digest(Path(folder)/"plans.json.gz"), arm,
                         policy.H, policy.HALF_LIFE)
        self.device = device
        self.maps = Maps({self.source:plans}, device)
        self.experts = gain_heads.load(bundle_from(folder, m), device)
        self.owner = self.maps.owner[0]
        if self.mode and (self.owner[:,:8,None] == self.owner[:,None,8:]).any():
            raise ValueError("A group cannot straddle the online low and fixed high bands")
        own = self.owner[:,:8].cpu().numpy()
        self.pool = (own[:,:,None] == own[:,None,:])
        self.action = self.maps.selected_action[0,:,:8].cpu().numpy()
        self.prior = self.maps.alpha[0,:,:8].cpu().numpy()
        self.low_basis = self.maps.dct[:,:8] @ self.maps.q[0]
        self.clock = self.start
        self.last = None
        self.mass = 0.
        self.cross = np.zeros((21,8))
        self.power = np.zeros((21,8))
        self.pending = {}

    def _advance(self, tick):
        if not self.start <= tick < self.end or tick < self.clock or tick == self.last:
            raise ValueError("Outside forecast month, backdated event, or prediction already issued at this tick")
        w = _weight(tick-self.clock)
        return w*self.mass, w*self.cross, w*self.power

    @torch.inference_mode()
    def predict(self, tick, X, B, channel_ids, target_ids, return_aux=False):
        tick = _tick(tick)
        mass, cross, power = self._advance(tick)
        ix = order(self.channels, channel_ids)
        ib = order(self.channels, target_ids)
        rev = order(target_ids, self.channels)
        x = _matrix(X,336,self.device)[:,ix]
        b = _matrix(B,96,self.device)[:,ib].double()
        raw = self.maps.raw_coefficients(self.experts(x[None],b[None]))[0,0]
        alpha = self.maps.alpha[0].clone()
        if self.mode:
            a = policy.strengths(self.prior,self.action,cross,power,mass,self.mode)
            if a.shape != (21,8) or not ((a >= 0.) & (a <= 1.)).all():
                raise ValueError("Invalid online strengths")
            alpha[:,:8] = torch.as_tensor(a,device=self.device)
        final = raw * alpha
        prediction = (b + self.maps.synthesize(final[None,None])[0,0].T)[None,:,rev]
        if not torch.isfinite(prediction).all():
            raise ValueError("Nonfinite prediction")
        if return_aux:
            groups = torch.arange(int(self.owner.max())+1,device=self.device)
            mask = self.owner[None] == groups[:,None,None]
            parts = self.maps.synthesize((final*mask)[:,None])[:,0].mT
            aux = dict(prediction=prediction, base_prediction=b[None,:,rev],
                       raw_coefficients=raw.T[None,:,rev], final_coefficients=final.T[None,:,rev],
                       component_predictions=parts[None,:,:,rev], owner=self.owner[rev],
                       alpha=alpha[rev], prior=self.maps.alpha[0,rev],
                       cross=torch.as_tensor(cross[rev],device=self.device),
                       power=torch.as_tensor(power[rev],device=self.device), mass=mass)
        if self.mode:
            self.pending[tick] = (raw[:,:8].cpu().clone(), b.cpu().clone())
        self.mass,self.cross,self.power = mass,cross,power
        self.clock = self.last = tick
        return aux if return_aux else prediction

    def _arrival(self, origin, now):
        stats = self._advance(now)
        if origin not in self.pending or now < origin + policy.H:
            raise ValueError("Unknown, already consumed, or immature forecast")
        return stats

    @torch.inference_mode()
    def settle(self, tick_of_forecast, Y, target_ids, available_at):
        """Consume a complete label once. Late arrivals are aged from maturity."""
        t,now = _tick(tick_of_forecast),_tick(available_at)
        mass,cross,power = self._arrival(t,now)
        y = _matrix(Y,96,self.device)[:,order(self.channels,target_ids)].double()
        raw,b = self.pending[t]
        target = ((y-b.to(self.device)).T[:,None] @ self.low_basis)[:,0].cpu().numpy()
        w = _weight(now-t-policy.H) / policy.H
        self.mass = mass + w
        self.cross = cross + w*np.einsum("cij,cj->ci",self.pool,raw.numpy()*target)
        self.power = power + w*np.einsum("cij,cj->ci",self.pool,raw.numpy()**2)
        self.clock = now
        del self.pending[t]

    def skip(self, tick_of_forecast, available_at):
        """Retire a mature forecast whose complete target will never be available."""
        t,now = _tick(tick_of_forecast),_tick(available_at)
        self.mass,self.cross,self.power = self._arrival(t,now)
        self.clock = now
        del self.pending[t]

    def save_state(self, path):
        """Atomically persist the event clock, sufficient statistics and pending forecasts."""
        record = dict(identity=self.identity,clock=self.clock,last=self.last,mass=self.mass,
                      cross=torch.from_numpy(self.cross),power=torch.from_numpy(self.power),
                      pending=self.pending)
        with NamedTemporaryFile(dir=Path(path).parent,delete=False) as f:
            tmp = Path(f.name)
        try:
            torch.save(record,tmp)
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)

    def load_state(self, path):
        """Resume on a fresh predictor only, so a live stream cannot be rewound."""
        if self.last is not None:
            raise ValueError("Resume on a fresh predictor")
        r = torch.load(path,map_location="cpu",weights_only=True)
        if r.get("identity") != self.identity:
            raise ValueError("State is for a different checkpoint or arm")
        now,last = _tick(r["clock"]),r["last"]
        mass = float(r["mass"])
        if not self.start <= now < self.end or not np.isfinite(mass) or mass < 0.:
            raise ValueError("Invalid stream time or mass")
        if last is not None and not self.start <= _tick(last) <= now:
            raise ValueError("Invalid forecast time")
        for name in ("cross","power"):
            v = r[name]
            if v.dtype != torch.double or v.shape != (21,8) or not torch.isfinite(v).all():
                raise ValueError("Invalid stream statistic")
        if (r["power"] < 0).any():
            raise ValueError("Invalid power")
        for t,(raw,b) in r["pending"].items():
            if last is None or not self.start <= _tick(t) <= last:
                raise ValueError("Invalid pending forecast time")
            for value,shape in ((raw,(21,8)),(b,(96,21))):
                if value.dtype != torch.double or value.shape != shape or not torch.isfinite(value).all():
                    raise ValueError("Invalid pending forecast")
        self.clock,self.last,self.mass = now,last,mass
        self.cross,self.power = r["cross"].numpy(),r["power"].numpy()
        self.pending = r["pending"]
        return self


def load_predictor(folder, arm="online", device="cpu"):
    return Predictor(folder,arm,device)
