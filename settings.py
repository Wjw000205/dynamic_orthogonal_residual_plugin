"""Validated, immutable configuration shared by the network, geometry and runner."""
from dataclasses import asdict, dataclass, replace
import hashlib
import json
import math


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


@dataclass(frozen=True)
class Config:
    version: str = "0.2"
    seed: int = 2027
    hidden_dim: int = 32
    dropout: float = .1
    local_length: int = 96
    bins: int = 16
    prototypes: int = 4
    context_window: int | None = None
    min_support: int = 64
    ood_quantile: float = .99
    filter_geometry_ood: bool = True
    rank_cap: int = 8
    pseudocount: float = 128.
    penalty: float = .001
    refine_steps: int = 20
    full_horizon: int = 192
    dct_dim: int = 64
    geometry_dtype: str = "float64"
    cross_view: str = "anonymous"
    identity_dim: int = 8
    random_control_stream: str = "spawned"
    lr: float = .001
    weight_decay: float = .0001
    batch_size: int = 64
    epochs: int = 20
    patience: int = 5
    block_length: int | None = None
    min_blocks: int = 8
    bootstrap: int = 200
    stability_quantile: float = .95

    def __post_init__(self):
        for key in ("hidden_dim","local_length","bins","prototypes","min_support","rank_cap","full_horizon","dct_dim",
                    "identity_dim","batch_size","epochs","patience","min_blocks","bootstrap"):
            if type(getattr(self,key)) is not int or getattr(self,key)<1:
                raise ValueError(key)
        for key in ("context_window","block_length"):
            v = getattr(self,key)
            if v is not None and (type(v) is not int or v<1):
                raise ValueError(key)
        if self.random_control_stream not in ("legacy","spawned") or self.cross_view not in ("anonymous","matched_anonymous","identity") or self.geometry_dtype!="float64" or self.version!="0.2":
            raise ValueError("unsupported method, dtype or version")
        if type(self.seed) is not int or not 0<=self.seed<2**32 or type(self.filter_geometry_ood) is not bool:
            raise ValueError("invalid seed or filter")
        if type(self.refine_steps) is not int or self.refine_steps<0 or not (0<=self.dropout<1 and 0<self.ood_quantile<=1 and 0<self.stability_quantile<1):
            raise ValueError("invalid probability or steps")
        for key in ("pseudocount","penalty","lr","weight_decay"):
            v=getattr(self,key)
            if not math.isfinite(v) or v<0 or (key=="lr" and v==0):
                raise ValueError(key)

    @property
    def digest(self):
        return fingerprint(asdict(self))

    def block_size(self,h):
        return self.block_length or max(h,96)


def legacy_exact(seed=2027):
    return Config(seed=seed,random_control_stream='legacy')


def matrix(seed):
    c=legacy_exact(seed)
    return {"legacy":c,"history96":replace(c,context_window=96),
            "geom_no_ood_filter":replace(c,filter_geometry_ood=False),
            "identity_cross":replace(c,cross_view="identity"),
            "matched_no_identity":replace(c,cross_view="matched_anonymous"),
            "combined":replace(c,cross_view="identity",context_window=96),
            "J1":replace(c,prototypes=1),"J2":replace(c,prototypes=2)}
