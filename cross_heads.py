"""Fit the gain experts at a task's native lookback and channel count (H=96).

The caller binds channel identities to the saved ordering. All dimensions refer
to that ordering. Ridge is channel-specific and the two neural heads are shared.
"""
import math

import torch
from torch import nn
from torch.nn import functional as F

from gain_heads import HORIZON, LAM, NAMES, _Temporal, _clock
from orthogonal_bands import cosine_basis

VERSION = "cross-heads-1"


def _features(x, b):
    if (x.ndim != 3 or min(x.shape) < 1 or b.shape != (len(x), HORIZON, x.shape[-1])
            or x.device != b.device or not x.is_floating_point() or not b.is_floating_point()):
        raise ValueError("Expected aligned floating histories and 96-step forecasts on one device")
    return torch.cat((x, b), 1).double().permute(2, 0, 1).contiguous()


class _AlignedTemporal(_Temporal):
    """Left-pad standardized history so the last 16 patches cover all forecast steps."""

    def forward(self, x):
        width = x.shape[-1]
        patch = self.patch.kernel_size[0]
        z = x.reshape(-1, 1, width)
        if width % patch:
            z = F.pad(z, ((-width) % patch, 0))
        z = self.patch(z)
        for layer in self.blocks:
            z = z + F.gelu(layer(z)) / math.sqrt(len(self.blocks))
        y = self.output(z[:, :, -(HORIZON // patch):]).transpose(1, 2)
        return y.reshape(*x.shape[:-1], HORIZON).tanh()


def _network(name, width, device):
    if name == "mlp":
        net = nn.Sequential(nn.Linear(width, 32), nn.GELU(), nn.Linear(32, HORIZON), nn.Tanh())
        output = net[2]
    elif name == "tcn":
        net = _AlignedTemporal()
        output = net.output
    else:
        raise ValueError(f"Unknown neural predictor {name}")
    nn.init.zeros_(output.weight)
    nn.init.zeros_(output.bias)
    return net.to(device=device, dtype=torch.float32)


def _train(name, inputs, target, init_seed, order_seed):
    start = _clock(inputs.device)
    torch.manual_seed(init_seed)
    net = _network(name, inputs.shape[-1], inputs.device)
    optimizer = torch.optim.AdamW(net.parameters(), lr=.001, weight_decay=.0001)
    stream = torch.Generator().manual_seed(order_seed)
    curves = []
    steps = 0
    for epoch in range(1, 7):
        errors = []
        order = torch.randperm(len(inputs), generator=stream).to(inputs.device)
        for ix in order.split(16):
            optimizer.zero_grad(set_to_none=True)
            error = net(inputs[ix]) - target[ix]
            loss = error.square().mean()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            steps += 1
            errors.append(loss.detach().double() * len(ix))
        mse = float(torch.stack(errors).sum() / len(inputs))
        if not math.isfinite(mse):
            raise ArithmeticError(f"Nonfinite {name} training loss at epoch {epoch}")
        curves.append(dict(epoch=epoch, fit_mse=mse))
    state = {key: value.detach().cpu() for key, value in net.state_dict().items()}
    receipt = dict(init_seed=init_seed, order_seed=order_seed, optimizer="AdamW", lr=.001,
                   weight_decay=.0001, clip_norm=1., batch=16, selected_epoch=6, steps=steps,
                   curve=curves, seconds=_clock(inputs.device)-start)
    return state, receipt


@torch.inference_mode(False)
@torch.enable_grad()
def fit(x, b, y, seed):
    """Use only the supplied fit windows. Return portable weights and a training receipt."""
    device = x.device
    start = _clock(device)
    raw = _features(x.detach(), b.detach())
    if y.shape != b.shape or y.device != device or not y.is_floating_point():
        raise ValueError("Expected aligned labels")
    channels, _, width = raw.shape
    residual = (y.detach().double() - b.detach().double()).permute(0, 2, 1)
    if not torch.isfinite(raw).all() or not torch.isfinite(residual).all():
        raise ValueError("Nonfinite fit sample")
    center = raw.mean(1, keepdim=True)
    scale = raw.std(1, correction=0, keepdim=True)
    scale = torch.where(scale > 1e-8, scale, 1.)
    z = (raw - center) / scale
    target = residual.transpose(0, 1) @ cosine_basis(HORIZON, device=device)
    intercept = target.mean(1, keepdim=True)
    gram = z.mT @ z / len(x)
    rhs = z.mT @ (target-intercept) / len(x)
    eye = torch.eye(width, dtype=z.dtype, device=device)
    ridge = torch.stack([torch.linalg.solve(gram + lam * eye, rhs) for lam in LAM], 1)
    if not torch.isfinite(ridge).all():
        raise ArithmeticError("Nonfinite ridge solution")
    schema = dict(version=VERSION, history=x.shape[1], horizon=HORIZON, channels=channels)
    bundle = dict(**schema, names=NAMES, center=center.cpu(), scale=scale.cpu(),
                  intercept=intercept.cpu(), ridge=ridge.cpu())
    params = {"off": 0, **{name: channels * (width+1) * HORIZON for name in NAMES[1:5]}}
    receipt = dict(**schema, seed=int(seed), n_fit=len(x), device=str(device),
                   torch=str(torch.__version__), lambdas=list(LAM), params=params,
                   ridge_seconds=_clock(device)-start)
    inputs = z.transpose(0, 1).clamp(-8., 8.).float()
    for j, name in enumerate(NAMES[5:]):
        state, stats = _train(name, inputs, residual.float(), int(seed)+j, int(seed)+9191)
        bundle[name], receipt[name] = state, stats
        params[name] = sum(v.numel() for v in state.values())
    receipt["seconds"] = _clock(device) - start
    return bundle, receipt


class _Predictors:
    def __init__(self, bundle, device):
        if bundle.get("version") != VERSION or tuple(bundle.get("names", ())) != NAMES:
            raise ValueError("Expert bundle version or action order mismatch")
        history = bundle.get("history")
        channels = bundle.get("channels")
        if (type(history) != int or history < 1 or type(channels) != int or channels < 1
                or bundle.get("horizon") != HORIZON):
            raise ValueError("Invalid saved task dimensions")
        self.input_shape = (history, channels)
        width = history + HORIZON
        shapes = {"center": (channels, 1, width), "scale": (channels, 1, width),
                  "intercept": (channels, 1, HORIZON), "ridge": (channels, len(LAM), width, HORIZON)}
        for key, shape in shapes.items():
            value = bundle.get(key)
            if (not torch.is_tensor(value) or value.shape != shape or value.dtype != torch.float64
                    or not torch.isfinite(value).all()):
                raise ValueError(f"Invalid {key} schema or weights")
            setattr(self, key, value.to(device))
        if not (self.scale > 0).all():
            raise ValueError("Invalid fit scale")
        self.basis = cosine_basis(HORIZON, device=device)
        self.nets = []
        for name in NAMES[5:]:
            net = _network(name, width, device)
            net.load_state_dict(bundle[name], strict=True)
            self.nets.append(net.requires_grad_(False).eval())

    @torch.inference_mode()
    def __call__(self, x, b):
        if x.shape[1:] != self.input_shape:
            raise ValueError("History or channel count disagrees with expert checkpoint")
        raw = _features(x.to(self.center.device), b.to(self.center.device))
        z = (raw - self.center) / self.scale
        linear = [(z @ w + self.intercept).transpose(0, 1) for w in self.ridge.unbind(1)]
        inputs = z.transpose(0, 1).clamp(-8., 8.).float()
        neural = [net(inputs).double() @ self.basis for net in self.nets]
        return torch.stack([torch.zeros_like(linear[0]), *linear, *neural], 2)


def load(bundle, device="cpu"):
    """Load ordered frozen heads. Output shape is [N,C,7,96] in the DCT frame."""
    return _Predictors(bundle, device)
