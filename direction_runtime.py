"""Single-stream deployment. The caller delivers complete matured labels via settle()."""
from pathlib import Path

import numpy as np
import torch

import direction_heads as heads
import direction_policy as policy
from cross_runtime import _tick
from gain_runtime import digest, order, read_plans
from k_policy import layout
from k_runtime import Predictor as DelayedPredictor
from orthogonal_bands import cosine_basis


class Predictor(DelayedPredictor):
    """Reuse the validated event clock, delayed settlement and checkpointed stream state."""

    def __init__(self, folder, arm="full", device="cpu"):
        folder = Path(folder)
        m = read_plans(folder)
        if (m["version"] != policy.VERSION or m["config"] != policy.CONFIG
                or m["actions"] != list(heads.NAMES) or arm not in (*policy.ARMS, "full_hf")):
            raise ValueError("Incompatible direction version, config or arm")
        if digest(folder/"experts.pt") != m["weights"]:
            raise ValueError("Wrong expert checkpoint")
        self.identity = (policy.VERSION, digest(folder/"plans.json.gz"), arm)
        self.channels = tuple(m["channels"])
        self.history = m["history"]
        self.task,self.fold,self.seed,self.base = m["task"],m["fold"],m["seed"],m["base"]
        self.start,self.end = m["start"],m["end"]
        self.device = device
        self.experts = heads.load(folder/"experts.pt",device,self.channels)
        self.plan = m["plans"][arm]
        gs,self.ids = layout(self.plan)
        if self.ids.shape != (len(self.channels),96):
            raise ValueError("Wrong group schema")
        self.labels = self.ids - self.ids[:, :1]
        self.starts = [np.r_[0,1+np.flatnonzero(np.diff(row))] for row in self.labels]
        self.first = np.r_[0,1+np.flatnonzero(np.diff(self.ids.ravel()))]
        self.prior = np.asarray([g["alpha"] for g in gs])[self.ids]
        self.owner = torch.as_tensor(self.labels,device=device)
        self.mask = torch.arange(int(self.labels.max())+1,device=device)[:,None,None] == self.owner
        self.dct = cosine_basis(96,device=device)
        self.clock,self.last,self.mass = self.start,None,0.
        self.pending = {}
        self.cross,self.power = np.zeros_like(self.prior),np.zeros_like(self.prior)

    @torch.inference_mode()
    def predict(self,tick,X,B,channel_ids,target_ids,return_aux=False):
        tick = _tick(tick)
        mass,cross,power = self._advance(tick)
        target_ids = tuple(target_ids)
        x = self._matrix(X,self.history,channel_ids)
        b = self._matrix(B,96,target_ids).double()
        rev = order(target_ids,self.channels)
        pred = self.experts(x[None],b[None]).cpu().numpy()
        raw = torch.as_tensor(policy.gather(pred,self.plan)[0],device=self.device)
        w = policy.strengths(self.plan,cross.ravel()[self.first],power.ravel()[self.first])
        alpha = torch.as_tensor(w[self.ids],device=self.device)
        final = raw * alpha
        out = (b+(final@self.dct.T).T)[None,:,rev]
        if not torch.isfinite(out).all():
            raise ValueError("Nonfinite forecast")
        self.pending[tick] = (raw.cpu().clone(),b.cpu().clone())
        self.clock,self.last,self.mass,self.cross,self.power = tick,tick,mass,cross,power
        if not return_aux:
            return out
        parts = ((self.mask*final)@self.dct.T).mT
        return dict(prediction=out,base_prediction=b[None,:,rev],owner=self.owner[rev],
                    component_predictions=parts[None,:,:,rev],ranks=self.mask.sum(-1).T[rev],
                    alpha=alpha[rev],enabled=alpha[rev]>0,raw_coefficients=raw.T[None,:,rev],
                    final_coefficients=final.T[None,:,rev])


def load_predictor(folder,arm="full",device="cpu"):
    return Predictor(folder,arm,device)
