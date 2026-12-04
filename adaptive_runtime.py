"""Deploy a calibrated Weather policy using only model files and the routed bank."""
import json
from pathlib import Path

import torch

from adaptive_experts import ExpertBank
from adaptive_policy import GROUPING, apply_policy, group_geometry, policy_geometry, required_experts
from oci_net import Geometry
from oci_runtime import file_sha, load_predictor as load_anchor, ordering


def _head(folder, name, manifest, spec, bank):
    path = folder / (name + ".pt")
    if file_sha(path) != manifest["heads"].get(name):
        raise ValueError(f"Expert checkpoint SHA mismatch for {name}")
    data = torch.load(path, map_location="cpu", weights_only=True)
    if data.get("version") != "fixed-bank-experts-1" or data.get("name") != name:
        raise ValueError(f"Expert version or binding mismatch for {name}")
    if any(data["inputs"].get(k) != manifest[k] for k in ("anchor", "bank")):
        raise ValueError(f"Expert was trained with different inputs for {name}")
    head = ExpertBank(**data["args"])
    slots = {"union": 1, "owner": bank.slots, "atomic": bank.union.shape[-1]}[GROUPING[name]]
    kind = "linear_pair" if "linear" in name else "tcn_pair" if "tcn" in name else name
    if (head.kind,head.slots,head.states,head.width) != (kind,slots,spec.states,spec.width):
        raise ValueError(f"Incompatible expert schema for {name}")
    head.load_state_dict(data["state"], strict=True)
    return head.eval()


def _validate_plan(plan, bank):
    if plan["fallback"] not in GROUPING or type(plan["gated"]) is not bool:
        raise ValueError("Invalid policy fallback or gate")
    state = torch.arange(len(bank.union),device=bank.union.device)
    g = Geometry(bank.union,bank.owner,bank.slots,state)
    groups = policy_geometry(plan,g)
    for key, entry in plan["states"].items():
        j = int(key)
        if j < 0 or j >= len(state) or key != str(j):
            raise ValueError("Unknown routed state")
        labels = {str(k) for k in groups.owner[j].tolist() if k >= 0}
        if set(entry["groups"]) != labels:
            raise ValueError("Policy groups disagree with the routed basis")
        for choice in entry["groups"].values():
            if GROUPING.get(choice["expert"]) != entry["grouping"] or type(choice["enabled"]) is not bool:
                raise ValueError("Expert binding or gate is invalid")
    return required_experts(plan,g)


class AdaptivePredictor:
    def __init__(self, anchor, plan, heads):
        self.spec = anchor.model.spec
        self.encoder = anchor.model.encoder
        self.bank = anchor.bank
        self.device = anchor.device
        self.plan = plan
        self.heads = heads

    @torch.inference_mode()
    def predict(self, X, B, channel_ids, target_ids, return_aux=False):
        x_order = ordering(self.spec.channels, channel_ids)
        b_order = ordering(self.spec.targets, target_ids)
        reverse = ordering(tuple(target_ids), self.spec.targets)
        if (X.ndim != 3 or B.ndim != 3 or X.size(0) != B.size(0) or X.size(1)<1
                or X.size(2) != len(x_order) or B.shape[1:] != (self.spec.horizon,len(b_order))):
            raise ValueError("Input schema or fixed horizon mismatch")
        x = X.to(self.device,torch.float32)[:,:,x_order]
        b = B.to(self.device,torch.float32)[:,:,b_order]
        g = self.bank(x,b)
        needed = required_experts(self.plan,g)
        if needed:
            z = self.encoder(x,b)
            values = {name:self.heads[name](z,group_geometry(g,name)) for name in sorted(needed)}
            coeff = apply_policy(self.plan,g,values)
        else:
            coeff = b.new_zeros(len(b),g.owner.size(1),b.size(2))
        pred = b+g.columns()@coeff
        if not return_aux:
            return pred[:,:,reverse]

        grouped = policy_geometry(self.plan,g)
        mask = grouped.masks()
        parts = (grouped.columns()[:,None]*mask[:,:,None])@coeff[:,None]
        ranks = mask.sum(-1)
        experts = []
        active = []
        for state,counts in zip(g.state.tolist(),ranks.tolist()):
            entry = self.plan["states"].get(str(state))
            names,enabled = [],[]
            for slot,count in enumerate(counts):
                choice = entry["groups"][str(slot)] if entry is not None and count else None
                names.append((choice["expert"] if choice else self.plan["fallback"]) if count else None)
                enabled.append(bool(count and (choice["enabled"] if choice else not self.plan["gated"])))
            experts.append(names)
            active.append(enabled)
        on = torch.tensor(active,dtype=torch.bool,device=self.device).reshape_as(ranks)
        return dict(prediction=pred[:,:,reverse],component_predictions=parts[...,reverse],
                    final_coefficients=coeff[...,reverse],state=g.state,owner=grouped.owner,
                    K=(ranks>0).sum(1),active_K=on.sum(1),component_ranks=ranks,
                    experts=experts,enabled=on,valid_masks=mask)


def load_predictor(folder, anchor_path, geometry_path, policy="adaptive_match_gate", device="cpu"):
    """Read the plan and only the expert weights it may execute. Targets follow caller B order."""
    folder = Path(folder)
    manifest = json.loads((folder/"plans.json").read_text(encoding="utf8"))
    if manifest.get("version") != "adaptive-fixed-bank-1":
        raise ValueError("Unsupported policy version")
    if policy not in manifest["policies"]:
        raise ValueError(f"Unknown policy {policy!r}")
    if file_sha(anchor_path) != manifest["anchor"] or file_sha(geometry_path) != manifest["bank"]:
        raise ValueError("Anchor or geometry SHA mismatch")
    anchor = load_anchor(anchor_path,geometry_path,device)
    plan = manifest["policies"][policy]
    needed = _validate_plan(plan,anchor.bank)
    heads = {key:_head(folder,key,manifest,anchor.model.spec,anchor.bank).to(device) for key in sorted(needed)}
    return AdaptivePredictor(anchor,plan,heads)
