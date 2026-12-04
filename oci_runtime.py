"""Versioned, schema-bound OCI prediction. Importing this module needs no experiment files."""
from dataclasses import asdict, dataclass
import hashlib
import math
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from oci_net import Config, Encoder, Geometry, Interaction, scalar_net
from plugin import context

VERSION = "oci-v2.0"
BANK_VERSION = "oci-bank-v2.0"
KINDS = ("initial","role_full","role_frozen_mlp","direct_refine","self_refine","cross_refine")
CODES = ("plain","walsh-popcount-v1")


def file_sha(path):
    with open(path,"rb") as stream:
        h = hashlib.sha256()
        for chunk in iter(lambda:stream.read(1<<20),b""):
            h.update(chunk)
        return h.hexdigest()


@dataclass(frozen=True)
class ModelSpec:
    channels: tuple
    targets: tuple
    horizon: int
    states: int
    bank_sha: str
    scale: str
    kind: str
    code: str = "walsh-popcount-v1"
    width: int = 32
    patch: int = 8
    hidden: int = 28
    tau: float = 1e-4
    layout: str = "per-target H-major, feature-minor; append route one-hot"
    version: str = VERSION

    def __post_init__(self):
        for ids in (self.channels,self.targets):
            if not ids or len(set(ids))!=len(ids) or any(not isinstance(i,str) or not i for i in ids):
                raise ValueError("invalid or duplicate channel IDs")
        if not set(self.targets)<=set(self.channels) or self.code not in CODES or self.kind not in KINDS:
            raise ValueError("unsupported input schema, encoding or readout")
        if self.version!=VERSION or min(self.horizon,self.states,self.width,self.patch,self.hidden)<1 or self.tau<=0:
            raise ValueError("invalid OCI version or dimensions")
        if self.layout!="per-target H-major, feature-minor; append route one-hot" or not self.scale or len(self.bank_sha)!=64:
            raise ValueError("invalid readout layout, scale or bank identity")

    def config(self,small=False):
        return Config(len(self.channels),tuple(self.channels.index(t) for t in self.targets),
                      width=self.width,patch=self.patch,descriptor=12 if small else 24,
                      vectors=8 if small else 16,tau=self.tau)


class RoleEncoder(Encoder):
    def __init__(self,spec):
        super().__init__(spec.config())
        self.encoding = spec.code
        signs = torch.tensor([[1-2*(bin(c&j).count("1")%2) for j in range(spec.width)]
                              for c in range(len(spec.channels))],dtype=torch.float32)
        if self.encoding==CODES[1] and signs.unique(dim=0).size(0)!=len(spec.channels):
            raise ValueError("Walsh role-code collision for saved schema and width")
        self.register_buffer("signs",signs,persistent=False)

    def features(self,x,b):
        n,l,_ = x.shape
        h,c = b.shape[1:]
        idx = list(self.cfg.targets)
        patches = F.pad(x.transpose(1,2),((-l)%self.cfg.patch,0),mode="replicate")
        t = self.patch(patches.unfold(-1,self.cfg.patch,self.cfg.patch))
        for conv in self.temporal:
            t = t + F.gelu(conv(F.pad(t,(0,0,1,1)).unfold(2,3,1).flatten(-2)))
        tokens = t*self.signs[None,:,None] if self.encoding==CODES[1] else t
        mem = (torch.einsum("ci,nipd->ncpd",self.channel[idx].softmax(-1),tokens)+t[:,idx]).contiguous()
        pos = (torch.arange(h,device=b.device,dtype=b.dtype)+1)/h
        freq = math.pi*(pos-.5/h)[:,None]*torch.arange(1,9,device=b.device)
        features = torch.stack((b,b-x[:,-1:,idx],b.diff(dim=1,prepend=b[:,:1]),pos[None,:,None].expand_as(b)),-1)
        q = self.query(torch.cat((features,freq.cos()[None,:,None].expand(n,-1,c,-1)),-1)).transpose(1,2)
        keys = self.key(mem.reshape(-1,mem.shape[-1])).reshape_as(mem)
        attn = (q@keys.transpose(-2,-1)/math.sqrt(q.shape[-1])).softmax(-1)
        z = self.combine(torch.cat((q,attn@mem,mem.mean(2,keepdim=True).expand_as(q)),-1)).transpose(1,2)
        return t,mem,z

    def forward(self,x,b):
        return self.features(x,b)[-1]


class Bank(nn.Module):
    def __init__(self,tensors,meta):
        super().__init__()
        self.meta = meta
        for key,value in tensors.items():
            self.register_buffer(key,value)
        self.slots = int(self.owner.max())+1
        Geometry(self.union,self.owner,self.slots).validate()

    def forward(self,x,b):
        length = self.meta["context_window"]
        z = (context(x[:,-length:] if length else x,b,self.meta["indices"])-self.mean)/self.std
        state = torch.zeros(len(b),dtype=torch.long,device=b.device)
        if len(self.centers) and not self.meta["global"]:
            dist,j = torch.cdist(z,self.centers,compute_mode="donot_use_mm_for_euclid_dist").min(1)
            j = j+1
            state = j.masked_fill((dist>self.cutoff)|(self.support[j]<self.meta["min_support"]),0)
        return Geometry(self.union[state],self.owner[state],self.slots,state)

    @classmethod
    def load(cls,path):
        payload = torch.load(path,map_location="cpu",weights_only=True)
        if payload.get("version")!=BANK_VERSION:
            raise ValueError("incompatible bank version")
        return cls(payload["tensors"],payload["meta"])


class BaseReadout(nn.Module):
    """Shared per-target MLP in the physical time frame; map into actual routed coordinates."""
    def __init__(self,spec,hidden):
        super().__init__()
        inputs = spec.horizon*spec.width+spec.states
        self.net = nn.Sequential(nn.Linear(inputs,hidden),nn.GELU(),nn.Linear(hidden,hidden),
                                 nn.GELU(),nn.Linear(hidden,spec.horizon))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self,features,u):
        return u.mT@self.net(features).transpose(1,2)


class SelfEdge(nn.Module):
    def forward(self,pair):
        return pair.new_zeros(pair.shape[:-1]+(1,))


class Structured(nn.Module):
    def __init__(self,spec,refine):
        super().__init__()
        cfg = spec.config(small=refine)
        self.local = spec.kind=="self_refine"
        self.tau = spec.tau
        self.blocks = nn.ModuleList(Interaction(cfg) for _ in range(2))
        if self.local:
            for block in self.blocks:
                block.edge = SelfEdge()
        self.radial = scalar_net(cfg.descriptor,cfg.descriptor,1,zero=True)
        self.context = None
        if refine:
            inputs = spec.horizon*spec.width+spec.states
            # Global context has access to every time position and the actual route.
            self.context = scalar_net(inputs,max(2,spec.hidden-8),spec.width)

    def forward(self,z,features,g,anchor):
        masks = g.masks()
        q = g.columns()[:,None]*masks[:,:,None]
        a0 = anchor.transpose(1,2).unsqueeze(-1)
        if not g.slots:
            return torch.zeros_like(anchor),torch.zeros_like(anchor)
        a = a0[:,:,None]*masks[:,None,:,:,None]
        rank = masks.sum(-1)[:,None,:,None,None]
        leverage = q.square().sum(-1)[:,None,:,:,None]
        z = z.transpose(1,2)
        if self.context is not None:
            z = z+self.context(features).unsqueeze(2)
        for block in self.blocks:
            a,_,_ = block(z,q,a,leverage,rank,"local" if self.local else "full")
        v = a.sum(2)-a0
        desc = self.blocks[-1].describe(z,q,a,leverage,rank)[0]
        valid = rank.squeeze(-1).bool()
        pooled = (desc*valid).sum(2)/valid.sum(2).clamp_min(1)
        norm = a0.norm(dim=-2,keepdim=True)
        unit = a0/norm.clamp_min(self.tau)
        r = torch.where(norm>self.tau,self.radial(pooled).unsqueeze(-1)*unit,0.)
        t = torch.where(norm>self.tau,v-unit*(unit*v).sum(-2,keepdim=True),v)
        return r.squeeze(-1).transpose(1,2),t.squeeze(-1).transpose(1,2)


class Model(nn.Module):
    def __init__(self,spec):
        super().__init__()
        self.spec = spec
        self.encoder = RoleEncoder(spec)
        self.initial = nn.Linear(spec.width,1)
        self.base = BaseReadout(spec,spec.hidden) if spec.kind not in ("initial","role_full") else None
        self.structured = Structured(spec,spec.kind!="role_full") if spec.kind in ("role_full","cross_refine","self_refine") else None
        self.direct = BaseReadout(spec,spec.hidden) if spec.kind=="direct_refine" else None
        self.register_buffer("enabled",torch.tensor(True))

    def train(self,mode=True):
        super().train(mode)
        for module in (self.encoder,self.initial,self.base):
            if module is not None and not any(p.requires_grad for p in module.parameters()):
                module.eval()
        return self

    def forward(self,x,b,g,output="prediction"):
        return self.decode(self.encoder(x,b),b,g,output)

    def decode(self,z,b,g,output="prediction"):
        u = g.columns()
        feat = z.transpose(1,2).flatten(2)
        route = F.one_hot(g.state,self.spec.states).to(z)[:,None].expand(-1,b.size(2),-1)
        feat = torch.cat((feat,route),-1)
        a0 = u.mT@self.initial(z).squeeze(-1)
        anchor = a0 if self.base is None else a0+self.base(feat,u)
        raw = anchor
        r,t = torch.zeros_like(anchor),torch.zeros_like(anchor)
        if self.structured is not None:
            r,t = self.structured(z,feat,g,anchor)
            raw = anchor+r+t
        if self.direct is not None:
            raw = anchor+self.direct(feat,u)
        final = raw*self.enabled
        if output=="coefficients":
            return final
        prediction = b+u@final
        if output=="prediction":
            return prediction
        if output!="aux":
            raise ValueError(output)
        masks = g.masks()
        parts = (u[:,None]*masks[:,:,None])@final[:,None]
        return dict(prediction=prediction,enabled=self.enabled,raw_initial_coefficients=a0,
                    raw_base_coefficients=anchor,raw_readout_update=anchor-a0,raw_radial_update=r,
                    raw_tangential_update=t,raw_direct_update=raw-anchor if self.direct is not None else torch.zeros_like(raw),
                    raw_final_coefficients=raw,final_coefficients=final,component_predictions=parts,
                    component_ranks=masks.sum(-1),valid_masks=masks,state=g.state)

    def save(self,path,provenance):
        from component_v06 import atomic_save
        atomic_save(path,dict(version=VERSION,spec=asdict(self.spec),state=self.state_dict(),provenance=provenance))

    @classmethod
    def load(cls,path):
        bundle = torch.load(path,map_location="cpu",weights_only=True)
        if bundle.get("version")!=VERSION:
            raise ValueError("incompatible formal OCI checkpoint")
        net = cls(ModelSpec(**bundle["spec"]))
        net.load_state_dict(bundle["state"])
        return net.eval()


def ordering(canonical,supplied):
    supplied = tuple(supplied)
    if len(supplied)!=len(canonical) or set(supplied)!=set(canonical):
        raise ValueError("missing, duplicate or unknown channel IDs")
    return [supplied.index(k) for k in canonical]


class Predictor:
    def __init__(self,model,bank,device):
        self.model = model.to(device).eval()
        self.bank = bank.to(device).eval()
        self.device = device

    @torch.inference_mode()
    def predict(self,X,B,channel_ids,target_ids,return_aux=False):
        spec = self.model.spec
        x_order = ordering(spec.channels,channel_ids)
        b_order = ordering(spec.targets,target_ids)
        if (X.ndim!=3 or B.ndim!=3 or X.size(0)!=B.size(0) or X.size(1)<1 or
            X.shape[-1]!=len(x_order) or B.shape[1:]!=(spec.horizon,len(b_order))):
            raise ValueError("input shape or fixed horizon mismatch")
        x = X.to(self.device,torch.float32)[:,:,x_order]
        b = B.to(self.device,torch.float32)[:,:,b_order]
        out = self.model(x,b,self.bank(x,b),"aux" if return_aux else "prediction")
        # All target-bearing return values follow the supplied B order.
        reverse = ordering(tuple(target_ids),spec.targets)
        if not return_aux:
            return out[:,:,reverse]
        for key in ("prediction","component_predictions","raw_initial_coefficients","raw_base_coefficients",
                    "raw_readout_update","raw_radial_update","raw_tangential_update","raw_direct_update",
                    "raw_final_coefficients","final_coefficients"):
            out[key] = out[key][...,reverse]
        return out


def load_predictor(model_path,geometry_path,device="cpu"):
    model = Model.load(model_path)
    if file_sha(geometry_path)!=model.spec.bank_sha:
        raise ValueError("geometry bank SHA mismatch")
    bank = Bank.load(geometry_path)
    spec = model.spec
    if (tuple(bank.meta["channels"])!=tuple(spec.channels) or tuple(bank.meta["targets"])!=tuple(spec.targets)
        or bank.meta["scale"]!=spec.scale or bank.union.shape[:2]!=(spec.states,spec.horizon)
        or tuple(bank.meta["indices"])!=spec.config().targets):
        raise ValueError("bank schema mismatch")
    return Predictor(model,bank,device)
