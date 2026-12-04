"""Inspect only the old Weather fit and select windows during an identical selected-head training replay."""
from collections import defaultdict
from contextlib import ExitStack
import math

import numpy as np
import pandas as pd
import torch

from native import sha, write
from native_oci_v2 import export_bank, windows, model_path
from oci_runtime import Model
from oci_stable import cap_norm
from oci_study import DEVICE, read
from study_oci_v2 import activate, select_rows
from train_weather_stability import CASE, PLAN, ROOT, output, regressor, risks

OUT = ROOT / "epoch0/limits"


class Moments:
    """Metrics of active scalars or vector norms; counts aggregate across all origins."""
    def __init__(self):
        self.values = {}

    def add(self, key, tensor):
        x = tensor.detach().double().reshape(-1)
        if x.numel() == 0:
            return
        n, sum_x, sq, peak = self.values.get(key, (0, 0., 0., None))
        maximum = x.abs().max()
        self.values[key] = (n + x.numel(), sum_x + x.sum(), sq + x.square().sum(),
                            maximum if peak is None else torch.maximum(maximum, peak))

    def rows(self, **ids):
        return [dict(**ids, layer=layer, metric=metric, count=n, mean=float(total/n),
                     rms=float((sq/n).sqrt()), max_abs=float(peak))
                for (layer, metric), (n, total, sq, peak) in self.values.items()]


class Capture:
    def __init__(self, net):
        self.net = net
        self.stats = Moments()
        self.buffer = {}

    def record(self, block_id):
        def hook(block, args, out):
            z, q, a, _, rank, _ = args
            updated, birth, pi = out
            limit = math.sqrt(z.shape[2])
            valid = rank.expand_as(a[..., :1, :]).squeeze(-1).squeeze(-1) > 0
            allowed = valid.unsqueeze(-2) & valid.unsqueeze(-1)
            # Reconstruct the matrix contractions at fixed weights and block inputs.
            raw_v = q.mT[:,None] @ self.buffer[block_id, "field"][:,:,None]
            v = cap_norm(raw_v, (-2,-1), 1.)
            bounded = cap_norm(a, -2, limit)
            ga = self.buffer[block_id, "gate"].tanh()
            def message(carrier):
                coeff = (carrier.mT @ bounded).squeeze(-1)
                mixed = (pi.unsqueeze(-1)*ga*coeff.unsqueeze(2)).sum(3)
                return carrier @ mixed.unsqueeze(-1)
            msg = message(v)
            torch.testing.assert_close(updated, a+msg+birth, atol=3e-6, rtol=1e-5)
            def norms(t):
                return t.norm(dim=-2).squeeze(-1)[valid]
            def add(name, x):
                self.stats.add((block_id,name),x)
            an = norms(a)
            vn = raw_v.square().sum((-2,-1)).sqrt()[valid]
            add("a_norm_before", an)
            add("a_clamped_fraction", (an>limit))
            add("a_retained_scale", limit / an.clamp_min(limit))
            add("V_frobenius_before", vn)
            add("V_normalized_fraction", vn>1)
            add("V_retained_scale", 1/vn.clamp_min(1))
            gate_d = 1-ga[allowed].square()
            birth_d = 1-self.buffer[block_id,"birth"][valid].tanh().square()
            for name,d in (("gate",gate_d),("birth",birth_d)):
                add(name+"_tanh_derivative",d)
                add(name+"_saturated_fraction",d<.1)
            add("message_norm", norms(msg))
            add("birth_norm", norms(birth))
            add("message_norm_with_raw_V_fixed_input", norms(message(raw_v)))
            if block_id==0:
                self.anchor_valid = a.sum(2).norm(dim=-2).squeeze(-1)>self.net.spec.tau
        return hook

    def remember(self, block_id, attr):
        def hook(module, args, out):
            self.buffer[block_id,attr] = out.detach()
        return hook

    def radial(self, module, args, out):
        derivative = 1 - (out.squeeze(-1)[self.anchor_valid] / module.limit).square()
        self.stats.add(("radial","tanh_derivative"),derivative)
        self.stats.add(("radial","saturated_fraction"),derivative<.1)
        self.stats.add(("radial","absolute_scalar"),out.squeeze(-1)[self.anchor_valid].abs())

    @torch.inference_mode()
    def inspect(self, data):
        self.net.eval()
        with ExitStack() as hooks:
            for j,block in enumerate(self.net.structured.blocks):
                for key in ("field","gate","birth"):
                    hooks.enter_context(getattr(block,key).register_forward_hook(self.remember(j,key)))
                hooks.enter_context(block.register_forward_hook(self.record(j)))
            hooks.enter_context(self.net.structured.radial.register_forward_hook(self.radial))
            for ix in torch.arange(len(data[0]),device=DEVICE).split(16):
                x,b,_,g = select_rows(data,ix)
                self.net(x,b,g)
        return self.stats


def grouped_parameters(net):
    groups = defaultdict(list)
    for name,p in net.structured.named_parameters():
        parts = name.split(".")
        key = ".".join(parts[:3]) if parts[0]=="blocks" else parts[0]
        groups[key].append(p)
    return groups


def flat(params, grads=False):
    values=[p.grad if grads else p for p in params]
    return torch.cat([v.detach().reshape(-1) for v in values])


def run():
    cache,meta,_,bp,bank = export_bank(CASE)
    data = {k:windows(cache,meta,k,n,bank)[0] for k,n in (("fit",384),("select",256))}
    OUT.mkdir(parents=True, exist_ok=True)
    activations, gradients, changes, parity = [],[],[],[]
    for seed in PLAN["seeds"]:
        source = model_path(CASE,seed,"initial") if seed==2027 else output(seed)/"initial.pt"
        rec = read(output(seed)/"stable_full.json")
        assert rec["sources"]["parent"]==sha(source) and rec["sources"]["bank"]==sha(bp)
        assert rec["sources"]["stable_code"]==sha("oci_stable.py")
        net = activate(regressor(Model.load(source).to(DEVICE),"stable_full",seed),"role_full")
        net.enabled.fill_(True)
        groups = grouped_parameters(net)
        initial = {k:flat(params).clone() for k,params in groups.items()}
        opt = torch.optim.AdamW((p for p in net.parameters() if p.requires_grad), lr=.001,weight_decay=.0001)
        stream = torch.Generator().manual_seed(seed+9191)
        n = len(data["fit"][0])
        for ep in range(7):
            fit = None
            if ep:
                net.train()
                total=0.
                for bidx,ix in enumerate(torch.randperm(n,generator=stream).to(DEVICE).split(16),1):
                    x,b,y,g=select_rows(data["fit"],ix)
                    a=net(x,b,g,"coefficients")
                    loss=(a-g.columns().mT@(y-b)).square().sum()/b.numel()
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    gnorms={k:flat(params,True).norm().item() for k,params in groups.items()}
                    opt.step()
                    gradients.extend(dict(seed=seed,epoch=ep,batch=bidx,group=k,L2_grad=val)
                                     for k,val in gnorms.items())
                    total+=float(loss)*len(ix)
                fit=total/n
            val=float(risks(net.eval(),data["select"])[:,0].mean())
            old=rec["trace"][ep]
            np.testing.assert_allclose(val,old["select"],rtol=1e-6,atol=1e-7)
            if ep:
                np.testing.assert_allclose(fit,old["fit"],rtol=1e-6,atol=1e-7)
            parity.append(dict(seed=seed,epoch=ep,fit=fit,select=val,delta_select_receipt=val-old["select"],
                               delta_fit_receipt=fit-old["fit"] if ep else None))
            for k,params in groups.items():
                w0,w=initial[k].double(),flat(params).double()
                changes.append(dict(seed=seed,epoch=ep,group=k,n=w.numel(),initial_norm=float(w0.norm()),
                                    L2_change=float((w-w0).norm()),max_abs_change=float((w-w0).abs().max())))
            for split,d in data.items():
                stats=Capture(net).inspect(d)
                activations.extend(stats.rows(seed=seed,epoch=ep,split=split))
        print(seed, "replay complete",flush=True)
    for filename,rows in (("activations",activations),("gradient_norms",gradients),
                          ("parameter_changes",changes),("replay",parity)):
        pd.DataFrame(rows).to_csv(OUT/(filename+".csv"),index=False)
    write(OUT/"receipt.json",dict(source=sha(__file__),stable_model=sha("oci_stable.py"),
          original_trainer=sha("train_weather_stability.py"),bank_sha=sha(bp),seeds=PLAN["seeds"],
          original_receipts={str(s):sha(output(s)/"stable_full.json") for s in PLAN["seeds"]},
          metrics="active target/components only, tanh saturation means derivative<0.1, vector size is a norm",
          fixed_input_counterfactual="message_norm_with_raw_V_fixed_input removes only the carrier normalization "
          "in the two contractions, recomputed separately inside each recorded block; no modified weights or downstream propagation",
          n_fit=n,n_select=len(data["select"][0])))


if __name__=="__main__":
    run()
