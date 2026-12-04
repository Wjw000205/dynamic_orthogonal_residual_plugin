"""Inference for gain-cal-v3. All risk adjustments are frozen before the forecast month."""
import math
from pathlib import Path

import torch

import gain_heads
from gain_runtime import bundle_from, read_plans
from soft_runtime import Maps as SoftMaps, Predictor as SoftPredictor

VERSION = "gain-cal-v3"
FIELDS = ("alpha_before", "uncertainty", "instability", "reversal", "attenuation")


def validate_calibration(plans):
    for name,targets in plans.items():
        required = name=="cal" or any(key in g for t in targets for g in t["groups"] for key in FIELDS)
        if not required:
            continue
        for t in targets:
            for g in t["groups"]:
                for key in (*FIELDS,"alpha"):
                    value = g.get(key)
                    if type(value) not in (float,int) or not 0.<=value<=1.:
                        raise ValueError(f"Invalid or missing {key} in {name}")
                if not math.isclose(g["alpha_before"]*g["attenuation"],g["alpha"],abs_tol=1e-12,rel_tol=0.):
                    raise ValueError("Executed strength disagrees with saved calibration")


class Maps(SoftMaps):
    """Apply exactly the final alpha once; v2 geometry and execution checks still apply."""
    def __init__(self,plans,device):
        validate_calibration(plans)
        super().__init__(plans,device)


class Predictor(SoftPredictor):
    def __init__(self,manifest,bundle,arm,device):
        validate_calibration({arm:manifest["plans"][arm]})
        super().__init__(manifest,bundle,arm,device)

    @torch.inference_mode()
    def predict(self,X,B,channel_ids,target_ids,return_aux=False):
        out = super().predict(X,B,channel_ids,target_ids,return_aux)
        if not return_aux:
            return out
        # The inherited predictor already restored target order, including the plans.
        slots = out["alpha"].shape[1]
        for key in FIELDS:
            rows = [[g.get(key,0.) for g in t["groups"]]+[0.]*(slots-len(t["groups"])) for t in out["plans"]]
            out[key] = torch.tensor(rows,dtype=torch.float64,device=self.device)
        out["has_calibration"] = (out["ranks"]>0) & ("alpha_before" in out["plans"][0]["groups"][0])
        return out


def load_predictor(folder,arm="cal",device="cpu"):
    folder = Path(folder)
    manifest = read_plans(folder)
    if manifest.get("version")!=VERSION or manifest.get("actions")!=list(gain_heads.NAMES):
        raise ValueError("Incompatible calibrated model version or action order")
    if arm not in manifest.get("plans",{}):
        raise ValueError(f"Unknown policy {arm}")
    return Predictor(manifest,bundle_from(folder,manifest),arm,device)
