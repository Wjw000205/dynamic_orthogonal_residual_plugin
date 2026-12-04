"""Scale-controlled Weather role_full with the v2 geometry and channel schema."""
from dataclasses import asdict
import math

import torch
from torch import nn

from oci_runtime import Bank, Model, ModelSpec, Predictor, file_sha

VERSION = "oci-role-full-bounded-v1"


def cap_norm(x, dimensions, limit):
    """Rescale a whole vector or matrix by one scalar; a zero vector stays zero."""
    norm = torch.linalg.vector_norm(x, dim=dimensions, keepdim=True, dtype=torch.float64)
    factor = limit / norm.clamp_min(limit)
    return x * factor.to(x.dtype)


class StableInteraction(nn.Module):
    def __init__(self, source):
        super().__init__()
        # Reuse actual modules so random initialization and checkpoint keys both match.
        self.field = source.field
        self.phi = source.phi
        self.edge = source.edge
        self.gate = source.gate
        self.psi = source.psi
        self.birth = source.birth

    def describe_bounded(self, z, q, bounded, leverage, rank):
        h = z.size(2)
        local = q[:, None] @ bounded
        energy = bounded.square().sum(-2, keepdim=True) / h
        field = z[:, :, None].expand(-1, -1, q.size(1), -1, -1)
        geometry = torch.cat((local, leverage.expand_as(local), energy.expand_as(local),
                              rank.expand_as(local) / h), dim=-1)
        return self.phi(torch.cat((field, geometry), -1)).mean(-2), field, local

    def describe(self, z, q, a, leverage, rank):
        bounded = cap_norm(a, -2, math.sqrt(z.size(2)))
        return self.describe_bounded(z, q, bounded, leverage, rank)

    def forward(self, z, q, a, leverage, rank, mode):
        limit = math.sqrt(z.size(2))
        bounded = cap_norm(a, -2, limit)
        desc, field, local = self.describe_bounded(z, q, bounded, leverage, rank)
        k = q.size(1)
        left = desc.unsqueeze(3).expand(-1, -1, -1, k, -1)
        pair = torch.cat((left, left.transpose(2, 3)), -1)
        valid = rank.squeeze(-1).squeeze(-1).bool()
        allowed = valid.unsqueeze(-2) & valid.unsqueeze(-1)
        if mode == "local":
            allowed = allowed & torch.eye(k, dtype=torch.bool, device=z.device)
        logits = self.edge(pair).squeeze(-1)
        pi = logits.masked_fill(~allowed, torch.finfo(logits.dtype).min).softmax(-1) * allowed

        v = cap_norm(q.mT[:, None] @ self.field(z)[:, :, None], (-2, -1), 1.)
        contracted = (v.transpose(-2, -1) @ bounded).squeeze(-1)
        gates = self.gate(pair).tanh()
        mixed = (pi.unsqueeze(-1) * gates * contracted.unsqueeze(2)).sum(3)
        msg = v @ mixed.unsqueeze(-1)

        neighbors = pi @ self.psi(desc)
        conditions = torch.cat((desc, neighbors), -1).unsqueeze(-2).expand(-1, -1, -1, z.size(2), -1)
        inputs = torch.cat((field, conditions, local, leverage.expand_as(local)), -1)
        # Orthogonal projection is a contraction, so this birth has norm at most sqrt(H).
        birth = q.mT[:, None] @ self.birth(inputs).tanh()
        return a + msg + birth, birth, pi


class StableRadial(nn.Sequential):
    def __init__(self, source, horizon):
        super().__init__(*source.children())
        self.limit = math.sqrt(horizon)

    def forward(self, descriptor):
        raw = super().forward(descriptor)
        return self.limit * (raw / self.limit).tanh()


class StableModel(Model):
    """Two bounded component-message increments and one bounded signed radial scalar."""
    def __init__(self, spec):
        if spec.kind != "role_full":
            raise ValueError("bounded interaction requires the role_full specification")
        super().__init__(spec)
        self.structured.blocks = nn.ModuleList(StableInteraction(block) for block in self.structured.blocks)
        self.structured.radial = StableRadial(self.structured.radial, spec.horizon)

    def save(self, path, provenance):
        from component_v06 import atomic_save
        atomic_save(path, dict(version=VERSION, spec=asdict(self.spec), state=self.state_dict(),
                               provenance=provenance))

    @classmethod
    def load(cls, path):
        data = torch.load(path, map_location="cpu", weights_only=True)
        if data.get("version") != VERSION:
            raise ValueError("incompatible bounded OCI checkpoint")
        model = cls(ModelSpec(**data["spec"]))
        model.load_state_dict(data["state"], strict=True)
        return model.eval()


def load_predictor(model_path, geometry_path, device="cpu"):
    model = StableModel.load(model_path)
    spec = model.spec
    if file_sha(geometry_path) != spec.bank_sha:
        raise ValueError("geometry bank SHA mismatch")
    bank = Bank.load(geometry_path)
    if (tuple(bank.meta["channels"]) != tuple(spec.channels) or tuple(bank.meta["targets"]) != tuple(spec.targets)
            or bank.meta["scale"] != spec.scale or bank.union.shape[:2] != (spec.states, spec.horizon)
            or tuple(bank.meta["indices"]) != spec.config().targets):
        raise ValueError("bank schema mismatch")
    return Predictor(model, bank, device)
