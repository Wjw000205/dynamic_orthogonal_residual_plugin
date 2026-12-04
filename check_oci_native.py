"""Interface check on cached, chronologically calibrated native forecasts. No fitting or scoring."""
from pathlib import Path

import numpy as np
import torch

from native import sha, write
from oci_net import Config, Geometry, OCINet
from oci_study import DEVICE, ROOT, read
from plugin import Plugin


def routed_geometry(parent,x,b):
    """Pack the original joint columns in original legacy component order."""
    j,_,ood = parent.route(x,b)
    state = j.masked_fill(ood | (parent.support[j]<parent.cfg.min_support),0)
    if parent.frame_policy=="global":
        state = torch.zeros_like(state)
    mask = parent.mask[state]
    q = parent.q[state].transpose(1,2).flatten(2)
    owner = torch.arange(mask.size(1),device=x.device)[None,:,None].expand_as(mask)
    return Geometry(q,owner.masked_fill(~mask,-1).flatten(1),mask.size(1),state)


@torch.no_grad()
def main():
    rows = []
    for folder in sorted(Path("reports").iterdir()):
        if not folder.is_dir():
            continue
        cache = folder/"cache"
        manifest = cache/"manifest.json"
        path = folder/"seed_2027/plugin.pt"
        if not manifest.exists() or not path.exists():
            rows.append(dict(case=folder.name,status="skipped",manifest=manifest.exists(),bank=path.exists()))
            continue
        meta = read(manifest)
        assert sha(meta["checkpoint"])==meta["checkpoint_hash"]
        for f in ("series.npy","fit_origins.npy","fit.npy"):
            assert sha(cache/f)==meta["files"][f]
        series = np.load(cache/"series.npy",mmap_mode="r")
        origins = np.load(cache/"fit_origins.npy")[:2]
        x = torch.as_tensor(np.stack([series[o-meta["L"]:o] for o in origins]),device=DEVICE)
        b = torch.as_tensor(np.load(cache/"fit.npy",mmap_mode="r")[:2].copy(),device=DEVICE)
        parent = Plugin.load(path,expected=meta,legacy_replay=True).to(DEVICE)
        g = routed_geometry(parent,x,b).validate()
        torch.manual_seed(1397)
        net = OCINet(Config(x.size(-1),tuple(meta["target_indices"]))).to(DEVICE).eval()
        o = net(x,b,g,True)
        assert torch.isfinite(o["final_prediction"]).all()
        torch.testing.assert_close(o["final_prediction"],b+o["component_predictions"].sum(1),rtol=2e-5,atol=3e-5)
        rows.append(dict(case=folder.name,status="forward_ok",scale=meta["scale"],native_sha=meta["checkpoint_hash"],
                         geometry_sha=sha(path),manifest_sha=sha(manifest),origins=origins.tolist(),
                         input=list(x.shape),output=list(b.shape),ranks=o["component_ranks"].tolist()))
    write(ROOT/"native_interface.json",rows)


if __name__=="__main__":
    main()

