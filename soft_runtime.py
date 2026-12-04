"""Inference for gain-soft-v2. Only the saved plans and matched weights are needed."""
from pathlib import Path

import torch

import gain_heads
from gain_runtime import Maps as HardMaps, bundle_from, order, read_plans

VERSION = "gain-soft-v2"


class Maps(HardMaps):
    """Compile per-group shrinkage in the chosen orthogonal frame.

    action is the executed action (0 for inactive columns). selected_action also
    retains expert assignments with zero shrinkage for raw output diagnostics.
    """
    def __init__(self, plans, device):
        super().__init__(plans, device)
        actions, scales = [], []
        for targets in plans.values():
            selected, weights = [], []
            for target in targets:
                assignments, factors = [0]*96, [0.]*96
                for g in target["groups"]:
                    a = g.get("alpha")
                    if type(a) not in (int, float) or not 0. <= a <= 1.:
                        raise ValueError("Shrinkage alpha must be a finite number in [0,1]")
                    if g["enabled"] != (a > 0.) or (g["action"] == 0 and a != 0.):
                        raise ValueError("Inconsistent action, enabled flag and alpha")
                    for col in g["cols"]:
                        assignments[col] = g["action"]
                        factors[col] = a
                selected.append(assignments)
                weights.append(factors)
            actions.append(selected)
            scales.append(weights)
        self.selected_action = torch.tensor(actions, device=device)
        self.alpha = torch.tensor(scales, dtype=torch.float64, device=device)

    def raw_coefficients(self, experts):
        """Gather before attenuation. Input [N,C,J,96], output [N,P,C,96]."""
        low = experts[:,None,:,:,:8] @ self.q
        idx = self.selected_action[None,:,:,None,:].expand(len(experts),-1,-1,1,-1)
        lo = low.gather(3, idx[...,:8])
        hi = experts[:,None,:,:,8:].expand(-1,len(self.names),-1,-1,-1).gather(3,idx[...,8:])
        return torch.cat((lo,hi),dim=-1).squeeze(3)

    def coefficients(self, experts):
        return self.raw_coefficients(experts)*self.alpha


class Predictor:
    def __init__(self, manifest, bundle, arm, device):
        self.manifest = manifest
        self.channels = manifest["channels"]
        if len(self.channels)!=21 or len(set(self.channels))!=21:
            raise ValueError("Invalid saved channel schema")
        self.plan = manifest["plans"][arm]
        if len(self.plan)!=len(self.channels):
            raise ValueError("Missing target plans")
        self.device = device
        self.maps = Maps({arm:self.plan}, device)
        self.experts = gain_heads.load(bundle, device)

    @torch.inference_mode()
    def predict(self, X, B, channel_ids, target_ids, return_aux=False):
        ix = order(self.channels,channel_ids)
        ib = order(self.channels,target_ids)
        rev = order(target_ids,self.channels)
        if X.ndim!=3 or X.shape[1:]!=(336,21) or B.shape!=(len(X),96,21):
            raise ValueError("Expected aligned Weather X[N,336,21] and B[N,96,21]")
        x = X.to(self.device)[:,:,ix]
        b = B.to(self.device,dtype=torch.float64)[:,:,ib]
        raw = self.maps.raw_coefficients(self.experts(x,b))
        a = raw*self.maps.alpha
        prediction = (b+self.maps.synthesize(a)[:,0].mT)[:,:,rev]
        if not return_aux:
            return prediction
        ranks, alpha, parts = [], [], []
        for k in range(int(self.maps.owner.max())+1):
            mask = self.maps.owner==k
            ranks.append(mask.sum(-1)[0,rev])
            alpha.append((mask*self.maps.alpha).amax(-1)[0,rev])
            parts.append(self.maps.synthesize(a*mask)[:,0].mT[:,:,rev])
        ranks = torch.stack(ranks,-1)
        alpha = torch.stack(alpha,-1)
        enabled = alpha>0
        return dict(prediction=prediction, base_prediction=b[:,:,rev],
                    component_predictions=torch.stack(parts,1),
                    raw_coefficients=raw[:,0].mT[:,:,rev], final_coefficients=a[:,0].mT[:,:,rev],
                    owner=self.maps.owner[0,rev], ranks=ranks, alpha=alpha,
                    K=(ranks>0).sum(-1), enabled=enabled, active_K=enabled.sum(-1),
                    active_rank=(ranks*enabled).sum(-1), plans=[self.plan[j] for j in rev],
                    expert_names=list(gain_heads.NAMES), month=self.manifest["fold"])


def load_predictor(folder, arm="soft", device="cpu"):
    folder = Path(folder)
    manifest = read_plans(folder)
    if manifest.get("version")!=VERSION or manifest.get("actions")!=list(gain_heads.NAMES):
        raise ValueError("Incompatible soft model version or action order")
    if arm not in manifest.get("plans",{}):
        raise ValueError(f"Unknown policy {arm}")
    return Predictor(manifest,bundle_from(folder,manifest),arm,device)
