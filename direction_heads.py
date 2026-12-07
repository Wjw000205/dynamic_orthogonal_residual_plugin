"""Frozen-space expert library, with one phase-sensitive DCT 8:32 specialist."""

import math

import torch
from torch import nn

import cross_heads
from gain_heads import _clock
from orthogonal_bands import cosine_basis

VERSION = "direction-heads-1"
NAMES = (*cross_heads.NAMES, "mid_phase")
H, LO, HI = 96, 8, 32


def _basis(device):
    k = torch.arange(H, dtype=torch.float64, device=device)
    sine = torch.sin(torch.pi * (k[:, None] + .5) * k[LO:HI] / H) * math.sqrt(2/H)
    return torch.cat([cosine_basis(H, device=device)[:, LO:HI], sine], dim=1)


def _features(x, b, basis):
    if x.ndim != 3 or x.shape[1] < H or b.shape != (len(x), H, x.shape[2]):
        raise ValueError("Expected at least 96 observed steps and 96 aligned forecasts")
    return torch.cat([x[:, -H:].mT.double() @ basis, b.mT.double() @ basis], dim=-1)


def _moments(z):
    scale = z.std(dim=0, correction=0)
    return z.mean(0), torch.where(scale > 1e-8, scale, 1.)


class MidPhase(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.local = nn.Sequential(nn.Linear(96, 48), nn.GELU())
        self.mix = nn.Parameter(torch.full((channels, channels), 1./channels))
        self.role = nn.Embedding(channels, 8)
        self.read = nn.Sequential(nn.Linear(104, 48), nn.GELU(), nn.Linear(48, HI-LO))
        nn.init.zeros_(self.read[-1].weight)
        nn.init.zeros_(self.read[-1].bias)

    def forward(self, z):
        local = self.local(z)
        role = self.role.weight.expand(len(z), -1, -1)
        raw = self.read(torch.cat([local, self.mix @ local, role], dim=-1))
        return 3. * torch.tanh(raw / 3.)


@torch.inference_mode(False)
@torch.enable_grad()
def fit_mid(x, b, y, seed):
    """Fit only on the supplied, fully observed fit windows."""
    start = _clock(x.device)
    if y.shape != b.shape or not len(x):
        raise ValueError("Missing or unaligned targets")
    basis = _basis(x.device)
    z = _features(x.detach(), b.detach(), basis)
    target = (y.detach().double() - b.detach().double()).mT @ basis[:, :HI-LO]
    if not torch.isfinite(z).all() or not torch.isfinite(target).all():
        raise ValueError("Nonfinite fit data")
    center, scale = _moments(z)
    mean, std = _moments(target)
    z = ((z - center) / scale).clamp(-8., 8.).float()
    target = ((target - mean) / std).float()
    torch.manual_seed(int(seed)+2)
    stream = torch.Generator().manual_seed(int(seed)+9191)
    net = MidPhase(z.shape[1]).to(x.device, dtype=torch.float32)
    optim = torch.optim.AdamW(net.parameters(), lr=.001, weight_decay=.0001)
    curve, steps = [], 0
    for epoch in range(1, 7):
        losses = []
        for ix in torch.randperm(len(z), generator=stream).to(x.device).split(16):
            optim.zero_grad(set_to_none=True)
            loss = (net(z[ix]) - target[ix]).square().mean()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
            optim.step()
            losses.append(loss.detach().double() * len(ix))
            steps += 1
        curve.append(dict(epoch=epoch, fit_mse=float(torch.stack(losses).sum()/len(z))))
    state = dict(center=center.cpu(), scale=scale.cpu(), mean=mean.cpu(), std=std.cpu(),
                 weights={k:v.detach().cpu() for k,v in net.state_dict().items()})
    stats = dict(init_seed=int(seed)+2, order_seed=int(seed)+9191, optimizer="AdamW",
                 lr=.001, weight_decay=.0001, clip_norm=1., batch=16, selected_epoch=6,
                 objective="mean squared standardized DCT coefficient residual, columns [8,32)",
                 steps=steps, curve=curve, params=sum(v.numel() for v in net.parameters()),
                 seconds=_clock(x.device)-start)
    return state, stats


def fit(x, b, y, seed, channel_ids):
    ids = list(channel_ids)
    if len(ids) != x.shape[-1] or len(set(ids)) != len(ids):
        raise ValueError("Invalid channel schema")
    original, stats = cross_heads.fit(x, b, y, seed)
    mid, receipt = fit_mid(x, b, y, seed)
    stats["mid_phase"] = receipt
    stats["seconds"] += receipt["seconds"]
    stats["params"]["mid_phase"] = receipt["params"]
    return dict(version=VERSION, names=NAMES, channel_ids=ids, original=original, mid_phase=mid), stats


class Experts:
    def __init__(self, bundle, device="cpu", channel_ids=None):
        if bundle.get("version") != VERSION or tuple(bundle.get("names", ())) != NAMES:
            raise ValueError("Direction checkpoint version or expert order mismatch")
        self.channel_ids = tuple(bundle["channel_ids"])
        c = bundle["original"]["channels"]
        if (len(self.channel_ids) != c or len(set(self.channel_ids)) != c or
                (channel_ids is not None and tuple(channel_ids) != self.channel_ids)):
            raise ValueError("Direction channel order mismatch")
        self.original = cross_heads.load(bundle["original"], device)
        self.basis = _basis(device)
        mid = bundle["mid_phase"]
        for name, width in [("center", 96), ("scale", 96), ("mean", HI-LO), ("std", HI-LO)]:
            v = mid[name]
            if v.shape != (c, width) or not torch.isfinite(v).all():
                raise ValueError("Invalid mid_phase statistics")
            if name in ("scale", "std") and (v <= 0).any():
                raise ValueError("Nonpositive scale")
            setattr(self, name, v.to(device))
        self.mid = MidPhase(c).to(device=device, dtype=torch.float32)
        self.mid.load_state_dict(mid["weights"], strict=True)
        self.mid.requires_grad_(False).eval()

    @torch.inference_mode()
    def __call__(self, x, b):
        x, b = x.to(self.basis.device), b.to(self.basis.device)
        old = self.original(x, b)
        z = ((_features(x, b, self.basis) - self.center) / self.scale).clamp(-8., 8.).float()
        q = torch.zeros_like(old[:, :, 0])
        q[..., LO:HI] = self.mid(z).double() * self.std + self.mean
        return torch.cat((old, q.unsqueeze(2)), dim=2)


def load(path, device="cpu", channel_ids=None):
    """Caller supplies X and B in the checkpoint's canonical channel order."""
    return Experts(torch.load(path, map_location="cpu", weights_only=True), device, channel_ids)
