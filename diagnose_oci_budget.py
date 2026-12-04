"""Matched-budget check using an independent, predeclared confirmation sample."""
import copy
import math
import pandas as pd
import torch

from component_v06 import atomic_save
from diagnose_oci_mechanism import (OUT, ARMS, AuditEncoder, directory, model, measure,
                                    pack, original, restore, selected)
from evaluate_v04 import digest
from factorial_v02 import generate
from native import sha, write
from oci_study import Control, DEVICE, PRIMARY, FrozenBank, count, read, subset, sync
from score_oci import admit

PLAN = read(OUT/"budget_protocol.json")
NEW = PLAN["new_arms"]
REUSE = ("initial","full","frozen_mlp","role_A","role_full","role_local","mlp","aligned_mlp","ridge","cap1","v05")


def template(seed,arm,bank):
    role = arm!="plain_A48"
    if arm=="role_frozen_mlp":
        torch.manual_seed(seed)
        net = Control("frozen_mlp",len(bank.support),bank.union.size(-1))
        net.encoder = AuditEncoder(net.encoder.cfg,True).requires_grad_(False)
        return net.to(DEVICE)
    return model(seed,role).set_stage("A")


def fit(seed,arm,bank,data):
    dest = directory(seed,arm)
    path,receipt = dest/"selected.pt",dest/"training.json"
    plain = arm=="plain_A48"
    parent = original(seed,"initial") if plain else directory(seed,"role_A")/"selected.pt"
    src = dict(parent=sha(parent),plan=sha(OUT/"budget_protocol.json"),code=sha(__file__),
               mechanism=sha("diagnose_oci_mechanism.py"),bank=sha(OUT.parent/f"bank-{seed}.pt"),
               fit=digest(*data["fit"][:3]),select=digest(*data["select"][:3]))
    net = template(seed,arm,bank)
    if receipt.exists():
        r = read(receipt)
        assert r["sha"]==sha(path) and r["sources"]==src
    else:
        anchor = selected(seed,"initial" if plain else "role_A",[])
        net.encoder.load_state_dict(anchor.encoder.state_dict())
        net.initial.load_state_dict(anchor.initial.state_dict())
        optimizer = torch.optim.AdamW(filter(lambda p:p.requires_grad,net.parameters()),lr=.002,weight_decay=.0001)
        rng = torch.Generator().manual_seed(seed+6100)
        n = len(data["fit"][0])
        for _ in range(24):
            torch.randperm(n,generator=rng)
        curve,best = [],float("inf")
        start = sync()
        for epoch in range(25):
            if epoch:
                net.train()
                if arm=="role_frozen_mlp":
                    net.encoder.eval()
                    net.initial.eval()
                for ix in torch.randperm(n,generator=rng).to(DEVICE).split(128):
                    x,b,y,g = subset(data["fit"],ix)
                    a = net(x,b,g,True if arm=="role_frozen_mlp" else "coefficients")
                    loss = (a-g.columns().mT@(y-b)).square().sum()/b.numel()
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    optimizer.step()
            net.eval()
            with torch.no_grad():
                values = []
                for ix in torch.arange(len(data["select"][0]),device=DEVICE).split(128):
                    x,b,y,g = subset(data["select"],ix)
                    values.append((net(x,b,g)-y).square().mean((1,2)))
                val = float(torch.cat(values).mean())
            assert math.isfinite(val)
            curve.append(val)
            if val<best:
                best,chosen,state = val,epoch,copy.deepcopy(net.state_dict())
        if arm!="role_frozen_mlp":
            ref = directory(seed,"extra_A" if plain else "role_extra_A")/"training.json"
            torch.testing.assert_close(torch.tensor(curve),torch.tensor([e["select"] for e in read(ref)["curve"][:25]]),
                                       atol=1e-6,rtol=1e-5)
        net.load_state_dict(state)
        net.enabled.fill_(best<float((data["select"][1]-data["select"][2]).square().mean()))
        atomic_save(path,dict(version=PLAN["version"],seed=seed,arm=arm,state=net.state_dict()))
        write(receipt,dict(sha=sha(path),sources=src,curve=curve,epoch=chosen,best=best,steps=288,preceding_steps=288,
                           total=count(net),trainable=sum(p.numel() for p in net.parameters() if p.requires_grad),
                           seconds=sync()-start))
    bundle = torch.load(path,map_location="cpu",weights_only=True)
    assert (bundle["version"],bundle["seed"],bundle["arm"])==(PLAN["version"],seed,arm)
    net.load_state_dict(bundle["state"])
    return net.eval()


def main():
    admitted = admit()
    prior = read(OUT/"lock.json")
    for item in prior["new"]:
        assert item["sha"]==sha(directory(item["seed"],item["arm"])/"selected.pt")
    models,banks = {},{}
    for s in PRIMARY:
        bank = FrozenBank.load(OUT.parent/f"bank-{s}.pt").to(DEVICE)
        samples,_ = generate(4,s,"core")
        data = {k:pack(samples[k],bank) for k in ("fit","select")}
        models[s] = {arm:fit(s,arm,bank,data) for arm in NEW}
        banks[s] = bank
    ids = dict(checkpoints=[dict(seed=s,arm=a,sha=sha(directory(s,a)/"selected.pt")) for s in PRIMARY for a in NEW],
               previous=sha(OUT/"lock.json"),original=sha(OUT.parent/"admitted.json"),plan=sha(OUT/"budget_protocol.json"))
    lock = OUT/"budget_lock.json"
    if lock.exists():
        assert read(lock)==ids
    else:
        write(lock,ids)
    samples,axes = generate(4,PLAN["confirmation_seed"],"core")
    sample = samples["test"]
    mu = torch.tensor(sample[-1],device=DEVICE).unsqueeze(-1)
    frames = []
    for s in PRIMARY:
        data = pack(sample,banks[s])
        for arm in list(REUSE)+NEW:
            if arm in NEW:
                net = models[s][arm]
            elif arm=="frozen_mlp":
                net = Control.load(original(s,arm)).to(DEVICE)
            else:
                net = selected(s,arm,admitted)
            frames.append(measure(s,arm,net,data,mu,torch.tensor(axes,device=DEVICE)))
    df = pd.concat(frames,ignore_index=True)
    df.to_csv(OUT/"budget_origins.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    df.groupby(["arm","seed"])[["signal","mse","mae"]].mean().to_csv(OUT/"budget_by_seed.csv")
    df.groupby("arm")[["signal","mse","mae"]].mean().to_csv(OUT/"budget_summary.csv")
    wide = df.pivot(index=["origin","seed"],columns="arm",values="signal")
    pairs = []
    for ref in ["cap1","v05","full","role_A","role_A48","role_local","role_frozen_mlp","aligned_mlp","ridge","plain_A48"]:
        d = (wide[ref]-wide.role_full).groupby("origin").mean()
        se = d.sem()
        pairs.append(dict(reference=ref,reference_minus_role_full=d.mean(),lower=d.mean()-1.96*se,upper=d.mean()+1.96*se))
    pd.DataFrame(pairs).to_csv(OUT/"budget_pairs.csv",index=False)
    write(OUT/"budget_receipt.json",dict(source=sha(__file__),sample=digest(*sample[0].tensors),signal=digest(sample[-1]),
          lock=sha(lock),origins=sha(OUT/"budget_origins.csv.gz"),rows=len(df),n=len(mu)))


if __name__=="__main__":
    main()

