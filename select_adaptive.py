"""Lock every monthly decision using historical labels only, before evaluation."""
import copy
from pathlib import Path

import numpy as np
import torch

from adaptive_data import Extension, OUT, PLAN
from adaptive_policy import FIXED, WEEK_TICKS, _gate, choose_policies, policy_geometry
from native import sha
from oci_net import Geometry
from oci_runtime import Model
from oci_study import DEVICE, read
from train_adaptive import EXTRA, coefficients, load_head
from train_weather_split import anchor_path
from weather_roll_data import locked


def verify(path):
    lock = read(path)
    if lock["protocol"] != sha(OUT/"protocol.json"):
        raise ValueError("Changed protocol")
    for p, digest in lock["files"].items():
        if sha(p) != digest:
            raise ValueError(f"Changed locked file {p}")
    return lock


def models(root, seed, timeline):
    ident = read(root/"union.json")["inputs"]
    expected = dict(anchor=sha(anchor_path(seed)), bank=timeline.identity["bank"],
                    timeline=sha(OUT/"timeline.json"), windows=sha(root.parent/"windows.json"),
                    seed=seed, fold=root.parent.name)
    if any(ident[k] != v for k,v in expected.items()) or any(sha(k)!=v for k,v in ident["code"].items()):
        raise ValueError("Changed training inputs")
    for name in (*FIXED, EXTRA):
        r = read(root/(name+".json"))
        if r["inputs"] != ident or r["sha"] != sha(root/(name+".pt")):
            raise ValueError("Mismatched trained expert")
    anchor = Model.load(anchor_path(seed)).to(DEVICE).eval()
    nets = {k:load_head(root/(k+".pt"),DEVICE) for k in FIXED}
    nets[EXTRA] = Model.load(root/(EXTRA+".pt")).to(DEVICE).eval()
    return anchor, nets


@torch.inference_mode()
def calibration(t, ids, anchor, nets):
    geos, base = [], []
    scores = {k:[] for k in nets}
    for i in range(0,len(ids),32):
        x,b,y,g = t.batch(ids[i:i+32])
        geos.append(g)
        z = anchor.encoder(x,b)
        error = y.double()-b
        base.append(error.square().mean((1,2)))
        target = g.columns().double().mT @ error
        for name,net in nets.items():
            a = coefficients(net,name,z,b,g).double()
            scores[name].append(((2*target-a)*a).sum(-1)/(b.size(1)*b.size(2)))
    def cat(field):
        return torch.cat([getattr(g,field) for g in geos]).cpu()
    return (Geometry(cat("basis"),cat("owner"),geos[0].slots,cat("state")),
            {k:torch.cat(v).cpu().numpy() for k,v in scores.items()},float(torch.cat(base).mean()))


def pooled_controls(plans, geo, gains, ticks, start):
    """Apply identical stability rule at coarser resolutions to the same raw updates."""
    raw = plans["adaptive_match"]
    owner = policy_geometry(raw,geo).owner.numpy()
    state = geo.state.numpy()
    totals = np.zeros(len(ticks))
    for s,entry in raw["states"].items():
        for k,choice in entry["groups"].items():
            mask = (state[:,None]==int(s)) & (owner==int(k))
            totals += np.where(mask,gains[choice["expert"]],0.).sum(1)
    edges = [int(start)+WEEK_TICKS*i//4 for i in range(5)]
    for suffix in ("global","state_gate"):
        plan = copy.deepcopy(raw)
        plan["gated"] = True
        for s,entry in plan["states"].items():
            take = state==int(s) if suffix=="state_gate" else np.ones_like(state,dtype=bool)
            evidence = _gate(ticks[take],totals[take],edges,geo.basis.size(1))
            for choice in entry["groups"].values():
                choice.update(enabled=evidence["enabled"],gate=evidence)
        plans["adaptive_match_"+suffix] = plan


def main():
    train_lock = OUT/"training_lock.json"
    verify(train_lock)
    files = {str(train_lock.as_posix()):sha(train_lock),"select_adaptive.py":sha("select_adaptive.py")}
    t = Extension()
    for fold,_,sel,gate,start,_ in t.folds():
        for seed in PLAN["seeds"]:
            root = OUT/fold/str(seed)
            anchor,nets = models(root,seed,t)
            gs,vs,base = calibration(t,sel,anchor,nets)
            for k,gain in vs.items():
                expected = read(root/(k+".json"))["select"]
                if abs(base-gain.sum(1).mean()-expected)>2e-6:
                    raise ValueError(f"Selection replay failed for {root}/{k}")
            gg,vg,_ = calibration(t,gate,anchor,nets)
            plans = choose_policies(gs,vs,gg,vg,t.ticks[gate],start)
            pooled_controls(plans,gg,vg,t.ticks[gate],start)
            path = root/"plans.json"
            locked(path,dict(version="adaptive-fixed-bank-1",anchor=sha(anchor_path(seed)),
                             bank=t.identity["bank"],heads={k:sha(root/(k+".pt")) for k in FIXED},
                             policies=plans))
            files[path.as_posix()] = sha(path)
            print(fold,seed,"locked",flush=True)
    locked(OUT/"policy_lock.json",dict(protocol=sha(OUT/"protocol.json"),files=files))


if __name__=="__main__":
    main()
