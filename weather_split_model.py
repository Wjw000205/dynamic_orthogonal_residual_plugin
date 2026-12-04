"""Weather ablations of the two bounded corrections about the same frozen anchor."""
from dataclasses import asdict, replace

import torch
from torch import nn

from oci_runtime import Bank, ModelSpec, Predictor, file_sha
from oci_stable import StableModel

VERSION = "oci-weather-bounded-split-v1"
ARMS = ("radial", "tangent", "joint")


class SingleCorrection(nn.Module):
    """Keep the original two bounded blocks; execute one output projection."""
    def __init__(self, source, arm):
        super().__init__()
        self.arm = arm
        self.tau = source.tau
        self.blocks = source.blocks
        if arm == "radial":
            self.radial = source.radial

    def forward(self, z, features, geometry, anchor):
        zero = torch.zeros_like(anchor)
        if not geometry.slots:
            return zero, zero
        masks = geometry.masks()
        q = geometry.columns()[:, None] * masks[:, :, None]
        a0 = anchor.transpose(1, 2).unsqueeze(-1)
        a = a0[:, :, None] * masks[:, None, :, :, None]
        rank = masks.sum(-1)[:, None, :, None, None]
        leverage = q.square().sum(-1)[:, None, :, :, None]
        z = z.transpose(1, 2)
        for block in self.blocks:
            a, _, _ = block(z, q, a, leverage, rank, "full")
        norm = a0.norm(dim=-2, keepdim=True)
        unit = a0 / norm.clamp_min(self.tau)
        if self.arm == "radial":
            desc = self.blocks[-1].describe(z, q, a, leverage, rank)[0]
            valid = rank.squeeze(-1).bool()
            pooled = (desc * valid).sum(2) / valid.sum(2).clamp_min(1)
            radial = torch.where(norm > self.tau, self.radial(pooled).unsqueeze(-1) * unit, 0.)
            return radial.squeeze(-1).transpose(1, 2), zero
        v = a.sum(2) - a0
        tangent = torch.where(norm > self.tau, v - unit * (unit * v).sum(-2, keepdim=True), v)
        return zero, tangent.squeeze(-1).transpose(1, 2)


class SplitModel(StableModel):
    def __init__(self, spec, arm):
        if arm not in ARMS:
            raise ValueError(f"unknown Weather correction arm {arm!r}")
        super().__init__(spec)
        self.arm = arm
        if arm != "joint":
            self.structured = SingleCorrection(self.structured, arm)
        self.encoder.requires_grad_(False)
        self.initial.requires_grad_(False)
        self.train(self.training)

    def save(self, path, provenance):
        from component_v06 import atomic_save
        atomic_save(path, dict(version=VERSION, arm=self.arm, spec=asdict(self.spec),
                               state=self.state_dict(), provenance=provenance))

    @classmethod
    def load(cls, path):
        data = torch.load(path, map_location="cpu", weights_only=True)
        if data.get("version") != VERSION:
            raise ValueError("incompatible Weather split checkpoint")
        model = cls(ModelSpec(**data["spec"]), data["arm"])
        model.load_state_dict(data["state"], strict=True)
        return model.eval()


def make_branch(anchor, arm, seed):
    """Use the stable_full initialization stream; inherit exactly the A path."""
    if anchor.spec.kind != "initial":
        raise ValueError("an initial-head anchor checkpoint is required")
    torch.manual_seed(seed + 129)
    spec = replace(anchor.spec, kind="role_full")
    model = SplitModel(spec, arm).to(anchor.initial.weight)
    model.encoder.load_state_dict(anchor.encoder.state_dict())
    model.initial.load_state_dict(anchor.initial.state_dict())
    return model


def load_predictor(model_path, geometry_path, device="cpu"):
    model = SplitModel.load(model_path)
    spec = model.spec
    if file_sha(geometry_path) != spec.bank_sha:
        raise ValueError("geometry bank SHA mismatch")
    bank = Bank.load(geometry_path)
    if (tuple(bank.meta["channels"]) != tuple(spec.channels) or tuple(bank.meta["targets"]) != tuple(spec.targets)
        or bank.meta["scale"] != spec.scale or bank.union.shape[:2] != (spec.states, spec.horizon)
        or tuple(bank.meta["indices"]) != spec.config().targets):
        raise ValueError("bank schema mismatch")
    return Predictor(model, bank, device)
