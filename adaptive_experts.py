"""Component-specific time-field predictors on an already routed orthogonal bank."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from oci_net import Geometry


def hidden_width(inputs, budget, temporal):
    """Pick the nearest whole hidden width for two layers and a scalar output."""
    kernel = 3 if temporal else 1
    linear = kernel * inputs + 3
    root = (math.sqrt(linear**2 + 4 * kernel * (budget - 1)) - linear) / (2 * kernel)
    lo = max(1, math.floor(root))
    return min((lo, lo + 1), key=lambda h: abs(kernel*h*h + linear*h + 1 - budget))


class TemporalHead(nn.Module):
    """Symmetric convolutions operate only on features known at the forecast origin."""

    def __init__(self, inputs, hidden):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv1d(inputs, hidden, 3, padding=1),
            nn.GELU(),
            nn.Conv1d(hidden, hidden, 3, dilation=2, padding=2),
            nn.GELU(),
        )
        self.output = nn.Linear(hidden, 1)

    def forward(self, features):
        # [N,C,H,D] -> independent time convolutions for each target.
        z = self.layers(features.flatten(0, 1).transpose(1, 2))
        return self.output(z.transpose(1, 2)).reshape(*features.shape[:-1], 1)


def make_head(kind, inputs, budget):
    if kind == "linear_pair":
        head = output = nn.Linear(inputs, 1)
    elif kind == "tcn_pair":
        head = TemporalHead(inputs, hidden_width(inputs, budget, temporal=True))
        output = head.output
    else:
        hidden = hidden_width(inputs, budget, temporal=False)
        output = nn.Linear(hidden, 1)
        head = nn.Sequential(
            nn.Linear(inputs, hidden), nn.GELU(),
            nn.Linear(hidden, hidden), nn.GELU(), output,
        )
    nn.init.zeros_(output.weight)
    nn.init.zeros_(output.bias)
    return head


class ExpertBank(nn.Module):
    """Predict full residual coefficients [N,R,C] from frozen [N,H,C,D] features.

    The caller supplies the grouping via Geometry.owner. The slot-to-head binding
    is part of the trained model. A private-head permutation must travel with the
    corresponding owner labels. Within a slot the time field depends on geometry
    only through leverage and rank, both invariant to an orthogonal basis change.
    """

    def __init__(self, kind, slots, width=32, states=5, budget=16000):
        super().__init__()
        if kind not in {"union", "shared", "private", "atomic", "linear_pair", "tcn_pair"}:
            raise ValueError(f"Unknown expert bank {kind!r}")
        if min(slots, width, states, budget) < 1 or (kind == "union" and slots != 1):
            raise ValueError("Invalid slot count or dimensions")
        self.kind = kind
        self.slots = slots
        self.width = width
        self.states = states
        heads = 1 if kind == "shared" else slots
        inputs = 2 * width + states + 3
        self.heads = nn.ModuleList(make_head(kind, inputs, budget / heads) for _ in range(heads))

    def forward(self, z, g: Geometry):
        n, horizon, channels, width = z.shape
        if width != self.width or g.slots != self.slots or g.basis.shape[:2] != (n, horizon):
            raise ValueError("Encoded features and group schema must agree")
        if g.state is None or g.state.shape != (n,):
            raise ValueError("A route ID is required for each sample")
        u = g.columns()
        masks = g.masks()
        route = F.one_hot(g.state, self.states).to(z.dtype)
        position = torch.arange(1, horizon + 1, device=z.device, dtype=z.dtype) / horizon
        sequence = z.transpose(1, 2)
        mean = sequence.mean(2, keepdim=True).expand_as(sequence)
        shared = torch.cat((sequence, mean), dim=-1)
        result = z.new_zeros((n, u.size(2), channels))
        for slot in range(self.slots):
            mask = masks[:, slot]
            q = u * mask[:, None]
            leverage = q.square().sum(-1, keepdim=True)
            rank = mask.sum(-1).to(z.dtype) / horizon
            conditions = torch.cat((
                leverage,
                rank[:, None, None].expand(-1, horizon, 1),
                position[None, :, None].expand(n, -1, -1),
                route[:, None].expand(-1, horizon, -1),
            ), dim=-1)
            features = torch.cat((shared, conditions[:, None].expand(-1, channels, -1, -1)), dim=-1)
            head = self.heads[0 if self.kind == "shared" else slot]
            # A common signed bound limits each projected field to norm sqrt(H).
            field = head(features).tanh().squeeze(-1).transpose(1, 2)
            result = result + q.mT @ field
        return result
