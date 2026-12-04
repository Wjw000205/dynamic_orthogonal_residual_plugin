"""OCI-Net. Geometry columns refer to forecast time in the same units as B."""
from dataclasses import asdict, dataclass
import math

import torch
from torch import nn
from torch.nn import functional as F

VERSION = "oci-v1"


@dataclass(frozen=True)
class Geometry:
    basis: torch.Tensor          # [N,H,R_padded]
    owner: torch.Tensor          # [N,R_padded], -1 for inactive columns
    slots: int
    state: torch.Tensor = None

    def columns(self):
        return self.basis.masked_fill((self.owner < 0)[:, None], 0)

    def masks(self):
        return self.owner[:, None] == torch.arange(self.slots, device=self.owner.device)[None, :, None]

    def validate(self, atol=3e-5):
        if self.slots < 0 or self.owner.dtype != torch.long or self.owner.shape != self.basis[:, 0].shape:
            raise ValueError("invalid geometry schema")
        if ((self.owner < -1) | (self.owner >= self.slots)).any():
            raise ValueError("invalid column owner")
        u = self.columns()
        torch.testing.assert_close(u.mT @ u, torch.diag_embed((self.owner >= 0).to(u)), atol=atol, rtol=atol)
        return self


@dataclass(frozen=True)
class Config:
    channels: int
    targets: tuple
    width: int = 32
    patch: int = 8
    descriptor: int = 24
    vectors: int = 16
    tau: float = 1.e-4
    mode: str = "full"


def scalar_net(inputs, hidden, outputs, zero=False):
    net = nn.Sequential(nn.Linear(inputs, hidden), nn.GELU(), nn.Linear(hidden, outputs))
    if zero:
        nn.init.zeros_(net[-1].weight)
        nn.init.zeros_(net[-1].bias)
    return net


class Encoder(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        d = cfg.width
        self.patch = nn.Linear(cfg.patch, d)
        self.temporal = nn.ModuleList(nn.Linear(3*d, d) for _ in range(2))
        self.channel = nn.Parameter(torch.zeros(cfg.channels, cfg.channels))
        self.query = nn.Linear(12, d)
        self.key = nn.Linear(d, d)
        self.combine = scalar_net(3*d, 2*d, d)

    def forward(self, x, b):
        n, length, channels = x.shape
        h, c = b.shape[1:]
        idx = list(self.cfg.targets)
        if channels != self.cfg.channels or c != len(idx) or n != len(b):
            raise ValueError("channel schema mismatch")
        patches = F.pad(x.transpose(1, 2), ((-length) % self.cfg.patch, 0), mode="replicate")
        tokens = self.patch(patches.unfold(-1, self.cfg.patch, self.cfg.patch))
        t = tokens
        for conv in self.temporal:
            windows = F.pad(t, (0,0,1,1)).unfold(2,3,1).flatten(-2)
            t = t + F.gelu(conv(windows))
        tokens = t
        pooled = torch.einsum("ci,nipd->ncpd", self.channel[idx].softmax(-1), tokens)
        # Retain target identity as well as an ordered, target-conditioned channel mixture.
        mem = (pooled + tokens[:, idx]).contiguous()
        pos = (torch.arange(h, device=b.device, dtype=b.dtype) + 1) / h
        phase = math.pi * (pos - 0.5/h)[:, None] * torch.arange(1, 9, device=b.device)
        base_features = torch.stack((b, b-x[:, -1:, idx], b.diff(dim=1, prepend=b[:, :1]),
                                     pos[None, :, None].expand_as(b)), -1)
        q = self.query(torch.cat((base_features, phase.cos()[None, :, None].expand(n,-1,c,-1)), -1)).transpose(1, 2)
        keys = self.key(mem.reshape(-1, mem.shape[-1])).reshape_as(mem)
        weights = (q @ keys.transpose(-2,-1) / math.sqrt(q.shape[-1])).softmax(-1)
        context = weights @ mem
        return self.combine(torch.cat((q, context, mem.mean(2, keepdim=True).expand_as(q)), -1)).transpose(1, 2)


class Interaction(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        d, s, m = cfg.width, cfg.descriptor, cfg.vectors
        self.field = nn.Linear(d, m)
        self.phi = scalar_net(d+4, s, s)
        self.edge = scalar_net(2*s, s, 1)
        self.gate = scalar_net(2*s, s, m, zero=True)
        self.psi = nn.Linear(s, s)
        self.birth = scalar_net(d+2*s+2, s, 1, zero=True)

    def describe(self, z, q, a, leverage, rank):
        # z [N,C,H,D], q [N,K,H,R], a [N,C,K,R,1]
        local = q[:, None] @ a
        energy = a.square().sum(-2, keepdim=True).expand_as(local)
        shape = local.shape
        field = z[:, :, None].expand(-1,-1,q.size(1),-1,-1)
        geometry = torch.cat((local, leverage.expand(shape), energy, rank.expand(shape)/z.size(2)), -1)
        return self.phi(torch.cat((field, geometry), -1)).mean(-2), field, local

    def forward(self, z, q, a, leverage, rank, mode):
        desc, field, local = self.describe(z, q, a, leverage, rank)
        k = q.size(1)
        left = desc.unsqueeze(3).expand(-1,-1,-1,k,-1)
        pair = torch.cat((left, left.transpose(2,3)), -1)
        valid = rank.squeeze(-1).squeeze(-1).bool()  # [N,1,K]
        allowed = valid.unsqueeze(-2) & valid.unsqueeze(-1)
        if mode == "local":
            allowed = allowed & torch.eye(k, dtype=torch.bool, device=z.device)
        logits = self.edge(pair).squeeze(-1)
        # All-masked rows receive finite logits, then zero mass.
        pi = logits.masked_fill(~allowed, torch.finfo(logits.dtype).min).softmax(-1) * allowed
        vec = q.mT[:, None] @ self.field(z)[:, :, None]
        contracted = (vec.transpose(-2,-1) @ a).squeeze(-1)
        msg = vec @ ((pi.unsqueeze(-1)*self.gate(pair)*contracted.unsqueeze(2)).sum(3).unsqueeze(-1))
        neighbors = pi @ self.psi(desc)
        cond = torch.cat((desc, neighbors), -1).unsqueeze(-2).expand(-1,-1,-1,z.size(2),-1)
        birth = torch.zeros_like(a)
        if mode != "no_birth":
            birth = q.mT[:, None] @ self.birth(torch.cat((field, cond, local, leverage.expand_as(local)), -1))
        return a + msg + birth, birth, pi


class OCINet(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        if (cfg.mode not in {"initial","full","local","plain","no_birth"} or cfg.tau <= 0
                or not cfg.targets or min(cfg.targets)<0 or max(cfg.targets)>=cfg.channels):
            raise ValueError("invalid OCI configuration")
        self.cfg = cfg
        self.encoder = Encoder(cfg)
        self.initial = nn.Linear(cfg.width, 1)
        self.blocks = nn.ModuleList(Interaction(cfg) for _ in range(2))
        self.radial = scalar_net(cfg.descriptor, cfg.descriptor, 1, zero=True)
        self.register_buffer("enabled", torch.tensor(True))
        self.stage = "C"

    def set_stage(self, stage):
        if stage not in ("A","B","C"):
            raise ValueError(stage)
        self.stage = stage
        for module in (self.encoder, self.initial):
            module.requires_grad_(stage != "B")
        self.blocks.requires_grad_(stage != "A" and self.cfg.mode != "initial")
        self.radial.requires_grad_(stage != "A" and self.cfg.mode not in ("initial","plain"))
        if self.cfg.mode == "no_birth":
            for block in self.blocks:
                block.birth.requires_grad_(False)
        return self.train(self.training)

    def train(self, mode=True):
        super().train(mode)
        if self.stage == "B":
            self.encoder.eval()
            self.initial.eval()
        return self

    def forward(self, x, b, geometry, diagnostics=False):
        z = self.encoder(x, b)
        return self.decode(z, b, geometry, diagnostics)

    def decode(self, z, b, geometry, diagnostics=False):
        u, masks = geometry.columns(), geometry.masks()
        q = u[:, None] * masks[:, :, None]
        a0 = u.mT @ self.initial(z).squeeze(-1)
        rank = masks.sum(-1)[:, None, :, None, None]
        leverage = q.square().sum(-1)[:, None, :, :, None]
        anchor = a0.transpose(1,2).unsqueeze(-1)
        norm = anchor.norm(dim=-2, keepdim=True)
        unit = anchor / norm.clamp_min(self.cfg.tau)
        radial, tangent = torch.zeros_like(anchor), torch.zeros_like(anchor)
        births, edges = [], []
        z = z.transpose(1,2)
        if self.stage != "A" and self.cfg.mode != "initial" and geometry.slots:
            a = anchor[:, :, None] * masks[:, None, :, :, None]
            for block in self.blocks:
                a, birth, pi = block(z, q, a, leverage, rank, self.cfg.mode)
                if diagnostics:
                    births.append(birth.squeeze(-1))
                    edges.append(pi)
            v = a.sum(2) - anchor
            if self.cfg.mode == "plain":
                tangent = v
            else:
                desc = self.blocks[-1].describe(z, q, a, leverage, rank)[0]
                valid = rank.squeeze(-1).bool()
                pooled = (desc*valid).sum(2)/valid.sum(2).clamp_min(1)
                radial = torch.where(norm > self.cfg.tau, self.radial(pooled).unsqueeze(-1)*unit, 0.)
                tangent = torch.where(norm > self.cfg.tau, v-unit*(unit*v).sum(-2,keepdim=True), v)
        final = (anchor + radial + tangent).squeeze(-1).transpose(1,2) * self.enabled
        if diagnostics == "coefficients":
            return final
        prediction = b + u @ final
        if not diagnostics:
            return prediction
        return dict(base_prediction=b, final_prediction=prediction, initial_coefficients=a0,
                    final_coefficients=final, component_predictions=q @ final[:,None],
                    component_ranks=masks.sum(-1), valid_masks=masks, state=geometry.state,
                    radial_update=radial.squeeze(-1).transpose(1,2),
                    tangential_update=tangent.squeeze(-1).transpose(1,2),
                    generation_branch_outputs=births, interaction_summary=edges)

    def save(self, path):
        from component_v06 import atomic_save
        atomic_save(path, dict(version=VERSION, config=asdict(self.cfg), stage=self.stage, state=self.state_dict()))

    @classmethod
    def load(cls, path):
        data = torch.load(path, map_location="cpu", weights_only=True)
        if data.get("version") != VERSION:
            raise ValueError("incompatible OCI checkpoint")
        model = cls(Config(**data["config"])).set_stage(data["stage"])
        model.load_state_dict(data["state"])
        return model.eval()

