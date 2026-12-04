"""Validated, privately owned FP32 inference image. The v03 selection schema is unchanged."""
import copy
import math
import torch
from torch import nn
from settings import fingerprint


def semantics(p):
    if p.stage not in ("SELECTED_ON", "SELECTED_OFF"):
        raise ValueError("preparation requires a bound selection")
    record = p.selection or {}
    if (record.get("policy") != "strict_positive_per_origin_S_select_v1" or not record.get("n", 0) > 0
            or not all(isinstance(record.get(k), str) and len(record[k]) == 64
                       for k in ("id", "dependencies", "origin_hash", "loss_hash"))
            or not all(math.isfinite(record.get(k, math.nan)) for k in ("base", "raw"))
            or record.get("enabled") != (record["raw"] < record["base"])):
        raise ValueError("invalid v03 selection schema or decision")
    if any(m.training for m in p.modules()):
        raise ValueError("expected eval throughout")
    state = p.state_dict()
    devices = {v.device for v in state.values()}
    if len(devices) != 1 or any(v.is_floating_point() and v.dtype != torch.float32 for v in state.values()):
        raise ValueError("only single-device FP32 is supported")
    spec = p.meta.get("decoder") or {}
    kind = getattr(p.experts, "decoder_kind", "scalar")
    basis = getattr(p.experts, "time_basis", None)
    if (p.experts.cfg != p.cfg or kind != spec.get("kind", "scalar") or kind not in ("scalar", "dct")
            or (basis is not None) != (kind == "dct") or p.frame_policy not in ("global", "routed")
            or tuple(p.meta.get("target_indices", p.indices)) != tuple(p.indices)
            or p.meta.get("H", p.h) != p.h):
        raise ValueError("incompatible inference schema")
    if basis is not None:
        dim = spec.get("dim")
        if tuple(basis.shape) != (p.h, dim) or any(head[-1].out_features != dim for head in p.experts.heads):
            raise ValueError("invalid time basis")
    elif any(head[-1].out_features != 1 for head in p.experts.heads):
        raise ValueError("invalid scalar head")
    if any(m.p != p.cfg.dropout for m in p.modules() if isinstance(m, nn.Dropout)):
        raise ValueError("dropout configuration mismatch")
    return dict(model_dependency_id=p.selection["dependencies"], selection_id=p.selection["id"],
                inference_format_version=1, context="v03_stats20", query="v03_forecast_diff_position4",
                frame_policy=p.frame_policy, decoder_kind=kind, basis_dim=None if basis is None else basis.shape[1],
                device=str(next(iter(devices))), dtype="float32", eval=True, dropout=p.cfg.dropout,
                autocast=False, compiled=False, config_hash=p.cfg.digest, geometry_version=p.meta.get("geometry_version"))


class PreparedPlugin(nn.Module):
    _semantics = staticmethod(semantics)

    def __init__(self, source):
        super().__init__()
        info = self._semantics(source)
        gate = source.gate()
        # Offline control and calibration reports are unnecessary for prediction.
        memo = {id(source.calibration): None} if source.calibration is not None else {}
        model = copy.deepcopy(source, memo).requires_grad_(False)
        object.__setattr__(self, "_model", model)
        self._info = info
        self.snapshot_id = fingerprint(info)
        self._gate = gate
        self.training = False
        self.audit_validate()
        self._sealed = True

    def audit_validate(self):
        if self._model.gate() != self._gate or fingerprint(self._semantics(self._model)) != self.snapshot_id:
            raise ValueError("snapshot binding mismatch")
        return True

    def __setattr__(self, name, value):
        if getattr(self, "_sealed", False):
            raise RuntimeError("immutable prepared snapshot")
        super().__setattr__(name, value)

    def __delattr__(self, name):
        if getattr(self, "_sealed", False):
            raise RuntimeError("immutable prepared snapshot")
        super().__delattr__(name)

    @property
    def metadata(self):
        return copy.deepcopy(self._info)

    @property
    def config(self):
        return copy.deepcopy(self._model.cfg)

    def state_dict(self, destination=None, prefix="", keep_vars=False):
        owned = self._model.state_dict(prefix=prefix, keep_vars=False)
        for key, tensor in owned.items():
            owned[key] = tensor.detach().clone()
        if destination is None:
            return owned
        destination.update(owned)
        if hasattr(destination, "_metadata"):
            destination._metadata.update(copy.deepcopy(owned._metadata))
        return destination

    def train(self, mode=True):
        if mode:
            raise RuntimeError("snapshot cannot train")
        return self

    def _reject(self, *args, **kwargs):
        raise RuntimeError("prepare a new snapshot for changed state or execution device")

    _apply = load_state_dict = _load_from_state_dict = requires_grad_ = mark_ready = select = fit_router = _reject
    register_buffer = register_parameter = add_module = _reject
    register_forward_hook = register_forward_pre_hook = _reject

    @torch.no_grad()
    def forward(self, x, base_pred, *args, **kwargs):
        if (torch.compiler.is_compiling() or torch.is_autocast_enabled("cuda") or torch.is_autocast_enabled("cpu")
                or x.dtype != torch.float32 or base_pred.dtype != torch.float32
                or x.device != self._model.q.device or base_pred.device != x.device):
            raise ValueError("unsupported prepared runtime")
        out = self._model._predict(self._gate, x, base_pred, *args, **kwargs)
        if isinstance(out, dict):
            out["channel_identity_mapping"] = copy.deepcopy(out["channel_identity_mapping"])
        return out
