"""Paired sensitivity of the archived Weather fits to forward limits, using fit/select only."""
import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from native import sha, write
from native_oci_v2 import model_path, windows
from oci_runtime import Bank, Model
from oci_stable import StableInteraction, cap_norm
from oci_study import DEVICE, read
from study_oci_v2 import activate, select_rows
from train_weather_stability import CASE, ROOT, output, regressor

DEST = ROOT/"epoch0/bounds"


class ScaledInteraction(StableInteraction):
    """Scale all caps together. Smooth caps have the same derivative at the origin."""
    def __init__(self, source, factor):
        super().__init__(source)
        self.factor = factor

    def describe(self, z, q, a, leverage, rank):
        bounded = cap_norm(a, -2, self.factor*math.sqrt(z.size(2)))
        return self.describe_bounded(z, q, bounded, leverage, rank)

    def smooth_cap(self, raw):
        return self.factor * (raw/self.factor).tanh()

    def forward(self, z, q, a, leverage, rank, mode):
        bounded = cap_norm(a, -2, self.factor*math.sqrt(z.size(2)))
        desc, field, local = self.describe_bounded(z, q, bounded, leverage, rank)
        k = q.size(1)
        left = desc.unsqueeze(3).expand(-1,-1,-1,k,-1)
        pair = torch.cat((left,left.transpose(2,3)),-1)
        valid = rank.squeeze(-1).squeeze(-1).bool()
        allowed = valid.unsqueeze(-2) & valid.unsqueeze(-1)
        if mode == "local":
            allowed = allowed & torch.eye(k,dtype=torch.bool,device=z.device)
        logits = self.edge(pair).squeeze(-1)
        pi = logits.masked_fill(~allowed,torch.finfo(logits.dtype).min).softmax(-1)*allowed
        v = cap_norm(q.mT[:,None] @ self.field(z)[:,:,None], (-2,-1), self.factor)
        contracted = (v.transpose(-2,-1) @ bounded).squeeze(-1)
        mixed = (pi.unsqueeze(-1)*self.smooth_cap(self.gate(pair))*contracted.unsqueeze(2)).sum(3)
        msg = v @ mixed.unsqueeze(-1)
        neighbors = pi @ self.psi(desc)
        cond = torch.cat((desc,neighbors),-1).unsqueeze(-2).expand(-1,-1,-1,z.size(2),-1)
        inputs = torch.cat((field,cond,local,leverage.expand_as(local)),-1)
        birth = q.mT[:,None] @ self.smooth_cap(self.birth(inputs))
        return a+msg+birth, birth, pi


@torch.inference_mode()
def evaluate(net, data):
    net.eval()
    stats = []
    for ix in torch.arange(len(data[0]),device=DEVICE).split(16):
        x,b,y,g = select_rows(data,ix)
        out = net(x,b,g,"aux")
        pred = out["prediction"].double()
        initial = out["raw_initial_coefficients"].double()
        anchor = b.double()+g.columns().double()@initial
        delta = pred-anchor
        needed = y.double()-anchor
        def avg(v):
            return v.mean((1,2))
        stats.append(torch.stack((avg((y.double()-pred).square()),avg(needed.square()),
                                  avg(needed*delta),avg(delta.square())),1))
    mse,anchor_mse,inner,energy = torch.cat(stats).mean(0).tolist()
    np.testing.assert_allclose(anchor_mse-mse,2*inner-energy,atol=1e-12,rtol=1e-9)
    return dict(mse=mse,anchor_mse=anchor_mse,gain=anchor_mse-mse,
                inner=inner,update_energy=energy)


def experiment(seed,factor,datasets,bank_path):
    parent = model_path(CASE,2027,"initial") if seed==2027 else output(seed)/"initial.pt"
    reference_path = output(seed)/"stable_full.json"
    reference = read(reference_path)
    assert reference["sources"]["parent"]==sha(parent)
    assert reference["sources"]["bank"]==sha(bank_path)
    assert reference["sources"]["stable_code"]==sha("oci_stable.py")
    assert reference["sources"]["trainer"]==sha("train_weather_stability.py")
    sources = dict(protocol=sha(DEST/"protocol.json"),source=sha(__file__),
                   original_receipt=sha(reference_path),parent=sha(parent),bank=sha(bank_path))
    file = DEST/f"seed_{seed}_factor_{factor:g}.json"
    if file.exists():
        record = read(file)
        if record["sources"]!=sources:
            raise ValueError(f"diagnostic receipt mismatch {file}")
        return record
    net = regressor(Model.load(parent),"stable_full",seed)
    net.structured.blocks = torch.nn.ModuleList(ScaledInteraction(b,factor) for b in net.structured.blocks)
    net.structured.radial.limit *= factor
    net = activate(net,"role_full")
    net.enabled.fill_(True)
    params = [p for p in net.parameters() if p.requires_grad]
    original_params = [p.detach().clone() for p in params]
    opt = torch.optim.AdamW(params,lr=.001,weight_decay=.0001)
    rng = torch.Generator().manual_seed(seed+9191)
    training = datasets["fit"]
    trace = []
    steps = 0
    failure = None
    for epoch in range(7):
        train_loss = None
        grad_norm = None
        if epoch:
            net.train()
            accumulated = 0.
            for batch,ix in enumerate(torch.randperm(len(training[0]),generator=rng).to(DEVICE).split(16),1):
                x,b,y,g = select_rows(training,ix)
                a = net(x,b,g,"coefficients")
                loss = (a - g.columns().mT@(y-b)).square().sum()/b.numel()
                if not torch.isfinite(loss):
                    failure = dict(epoch=epoch,batch=batch,reason="nonfinite loss")
                    break
                opt.zero_grad(set_to_none=True)
                loss.backward()
                if any(not p.grad.isfinite().all() for p in params if p.grad is not None):
                    failure = dict(epoch=epoch,batch=batch,reason="nonfinite gradient")
                    break
                if batch==1:
                    grad_norm = float(torch.stack([p.grad.double().norm() for p in params if p.grad is not None]).norm())
                opt.step()
                if any(not p.isfinite().all() for p in params):
                    failure = dict(epoch=epoch,batch=batch,reason="nonfinite parameter")
                    break
                steps += 1
                accumulated += loss.item()*len(ix)
            if failure:
                break
            train_loss = accumulated/len(training[0])
        scores = {split:evaluate(net,ds) for split,ds in datasets.items()}
        drift = float(torch.stack([(p.detach().double()-p0).norm() for p,p0 in zip(params,original_params)]).norm())
        trace.append(dict(epoch=epoch,train_loss=train_loss,first_batch_grad_norm=grad_norm,
                          trainable_weight_drift=drift,**scores))
    if factor==1:
        assert len(trace)==len(reference["trace"]) and not failure
        np.testing.assert_allclose([e["select"]["mse"] for e in trace],
                                   [e["select"] for e in reference["trace"]],atol=5e-7,rtol=1e-6)
        np.testing.assert_allclose([e["train_loss"] for e in trace[1:]],
                                   [e["fit"] for e in reference["trace"][1:]],atol=5e-7,rtol=1e-6)
    best = min(trace,key=lambda t:t["select"]["mse"])
    record = dict(seed=seed,factor=factor,sources=sources,steps=steps,failure=failure,
                  chosen_epoch=best["epoch"],trace=trace,device=str(DEVICE),torch=str(torch.__version__))
    write(file,record)
    print(seed,factor,"best",best["epoch"],"last fit/select gain",
          trace[-1]["fit"]["gain"],trace[-1]["select"]["gain"],flush=True)
    return record


def main():
    protocol = read(DEST/"protocol.json")
    bank_path = Path("reports_oci_v2/banks")/(CASE+".pt")
    cache = Path("reports")/CASE/"cache"
    bank = Bank.load(bank_path).to(DEVICE)
    meta = read(cache/"manifest.json")
    assert bank.meta["manifest"]==sha(cache/"manifest.json")
    datasets = {}
    for split,n in (("fit",384),("select",256)):
        data,origins = windows(cache,meta,split,n,bank)
        assert read(Path("reports_oci_v2")/CASE/(split+"_origins.json"))==origins.tolist()
        datasets[split] = data
    rows = []
    for seed in protocol["seeds"]:
        for factor in protocol["multipliers"]:
            result = experiment(seed,factor,datasets,bank_path)
            for row in result["trace"]:
                flat = {k:v for k,v in row.items() if k not in ("fit","select")}
                for split in ("fit","select"):
                    flat.update({split+"_"+k:v for k,v in row[split].items()})
                rows.append(dict(seed=seed,factor=factor,selected=result["chosen_epoch"],**flat))
    pd.DataFrame(rows).to_csv(DEST/"epochs.csv",index=False)


if __name__=="__main__":
    main()
