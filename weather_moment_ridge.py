"""A strict orthogonal decomposition of the full Weather horizon. No learned bank required."""
import torch

from orthogonal_bands import low_moments


def frame(device):
    groups = low_moments(96,8,device=device)
    high = groups.pop("higher")
    groups.update(high8_15=high[:,:8],high16_31=high[:,8:24],high32_95=high[:,24:])
    return groups


def features(x,b):
    return torch.cat((x,b),1).double().permute(2,0,1)


def predict(model,x,b,channel_ids,target_ids,return_aux=False,include_high=True):
    """The saved channel order is mandatory. X and B use the archived native scale."""
    if list(channel_ids)!=model["channels"] or list(target_ids)!=model["channels"]:
        raise ValueError("Expected the saved Weather input and target order")
    if model["version"]!="weather-moment-ridge-1" or x.shape[1:]!=(336,21) or b.shape!=(len(x),96,21):
        raise ValueError("Invalid checkpoint version or tensor dimensions")
    z = (features(x,b)-model["center"])/model["scale"]
    coef = z@model["weights"]+model["bias"]
    parts = {}
    enabled = {}
    start = 0
    for name,q in model["basis"].items():
        stop = start+q.size(1)
        parts[name] = q@coef[:,:,start:stop].permute(1,2,0)
        enabled[name] = model["enabled"].get(name,torch.zeros(b.size(2),dtype=torch.bool,device=b.device))
        if not include_high and name.startswith("high"):
            parts[name] = torch.zeros_like(parts[name])
            enabled[name] = torch.zeros_like(enabled[name])
        start = stop
    prediction = b+sum(parts.values())
    return dict(prediction=prediction,components=parts,enabled=enabled) if return_aux else prediction
