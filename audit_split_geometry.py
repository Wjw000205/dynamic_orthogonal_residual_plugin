"""Post hoc Weather geometry diagnostics. No expert fitting or forecast selection."""
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.fft import dct

from adaptive_data import OUT
from native import sha, write
from oci_study import read
from replay_adaptive import Archive

DEST = OUT / "split_audit"
SEED = 930274
DRAWS = 512


def verify_parent(bank):
    source = Path("reports/weather_DLinear_96/seed_2027/plugin.pt")
    if not source.exists():
        return "parent unavailable, used hashed exported bank"
    if sha(source) != bank.meta["source"]:
        raise ValueError("Historical parent hash mismatch")
    raw = torch.load(source, map_location="cpu", weights_only=True)["state"]
    for s in range(len(bank.owner)):
        for k in range(raw["mask"].shape[1]):
            q = raw["q"][s,k][:,raw["mask"][s,k]]
            torch.testing.assert_close(q,bank.union[s][:,bank.owner[s]==k].cpu(),rtol=0,atol=0)
    return "all parent masked slots equal the exported basis exactly"


def shape_tables(basis,owner):
    groups = {}
    shapes = []
    error = 0.
    for s,(u,labels) in enumerate(zip(basis,owner)):
        valid = u[:,labels>=0]
        if not valid.size:
            continue
        error = max(error,float(np.max(abs(valid.T @ valid-np.eye(valid.shape[1])))))
        for k in np.unique(labels[labels>=0]):
            q = groups[s,int(k)] = u[:,labels==k]
            power = np.square(dct(q,norm="ortho",axis=0)).mean(1)
            shapes.append(dict(state=s,slot=k,rank=q.shape[1],dc=power[0],first4=power[:4].sum(),
                               first8=power[:8].sum(),roughness=np.square(np.diff(q,axis=0)).sum()/q.shape[1]))
    pairs = []
    for (s,k),(t,j) in combinations(groups,2):
        a,b = groups[s,k],groups[t,j]
        cos = np.linalg.svd(a.T@b,compute_uv=False)
        trace = float(cos@cos)
        pairs.append(dict(state_a=s,slot_a=k,state_b=t,slot_b=j,same_slot=k==j,
                          projector_cos=trace/np.sqrt(a.shape[1]*b.shape[1]),max_principal_cos=cos.max(),
                          fraction_a=trace/a.shape[1],fraction_b=trace/b.shape[1]))
    if error>1e-5:
        raise ValueError("Invalid union")
    pd.DataFrame(shapes).to_csv(DEST/"geometry_shape.csv",index=False)
    pd.DataFrame(pairs).to_csv(DEST/"geometry_overlap.csv",index=False)
    return error


@torch.inference_mode()
def sample(archive,ids):
    data = []
    for begin in range(0,len(ids),32):
        _,b,y,g = archive.batch(ids[begin:begin+32])
        e = y.double()-b
        u = g.columns().double()
        a = u.mT@e
        outside = (e-u@a).square().mean(1)
        total = e.square().mean(1)
        data.append(tuple(z.cpu().numpy() for z in (g.state,a,total,outside)))
    return tuple(np.concatenate(x) for x in zip(*data))


def cca(cov,r0):
    """Largest centered canonical correlation. Supports batched, possibly singular blocks."""
    def invsqrt(m):
        w,v = np.linalg.eigh(m)
        ok = w > w[...,-1:]*1e-12
        factor = np.where(ok,1/np.sqrt(np.where(ok,w,1.)),0.)
        return (v*factor[...,None,:]) @ v.swapaxes(-1,-2),ok.any(-1)
    a,ok_a = invsqrt(cov[...,:r0,:r0])
    b,ok_b = invsqrt(cov[...,r0:,r0:])
    whitened = a @ cov[...,:r0,r0:] @ b
    return np.where(ok_a&ok_b,np.linalg.svd(whitened,compute_uv=False)[...,0],np.nan)


def dependence(archive,fold,s,select,train,labels,rotations):
    # Each route has two active groups. Fit PCA within the SAME union only on
    # earlier fit labels after per-channel centering. Never use it for forecasts.
    active = labels>=0
    a = select[:,active].transpose(2,0,1)
    r0 = int((labels==0).sum())
    assert np.array_equal(labels[active],np.repeat([0,1],[r0,a.shape[-1]-r0]))
    centered = a-a.mean(1,keepdims=True)
    cov = centered.transpose(0,2,1)@centered
    orig = cca(cov,r0)
    rot = rotations[s]
    rotated = cca(rot[:,None].transpose(0,1,3,2)@cov@rot[:,None],r0)
    # An orthogonal rotation inside either original group must not change this statistic.
    sign = np.eye(a.shape[-1])
    sign[:r0,:r0] = np.eye(r0)[::-1]
    sign[r0:,r0:] = -np.eye(a.shape[-1]-r0)[::-1]
    np.testing.assert_allclose(orig,cca(sign.T@cov@sign,r0),atol=1e-10)
    pca = np.full_like(orig,np.nan)
    if len(train)>1:
        hist = train[:,active].transpose(2,0,1)
        hist = hist-hist.mean(1,keepdims=True)
        axes = np.linalg.eigh((hist.transpose(0,2,1)@hist).sum(0))[1][:,::-1]
        pca = cca(axes.T@cov@axes,r0)
    rows = []
    for c,channel in enumerate(archive.bank.meta["targets"]):
        rows.append(dict(fold=fold,state=s,channel=channel,n=len(select),fit_n=len(train),owner_cca=orig[c],
                         random_median_cca=np.nanmedian(rotated[:,c]),past_pca_cca=pca[c],
                         lower_than_random_median=bool(orig[c]<np.nanmedian(rotated[:,c])) if np.isfinite(orig[c]) else None))
    return rows


def main():
    DEST.mkdir(parents=True,exist_ok=True)
    t = Archive()
    bank = t.bank
    parent = verify_parent(bank)
    basis,owner = bank.union.cpu().double().numpy(),bank.owner.cpu().numpy()
    gram = shape_tables(basis,owner)
    rng = np.random.default_rng(SEED)
    rotations = {}
    for s,labels in enumerate(owner):
        r = int(sum(labels>=0))
        if r:
            # QR signs do not affect the resulting subspaces.
            rotations[s] = np.linalg.qr(rng.normal(size=(DRAWS,r,r)))[0]
    energy,depend = [],[]
    max_err = 0.
    for path in sorted(OUT.glob("2021-*/windows.json")):
        fold = path.parent.name
        if sha(path)!=read(path.parent/"2027/union.json")["inputs"]["windows"]:
            raise ValueError("Changed historical windows")
        train_s,train_a,_,_ = sample(t,t.indices(fold,"fit"))
        state,a,total,outside = sample(t,t.indices(fold,"evaluation"))
        max_err = max(max_err,float(np.max(abs(total-outside-np.square(a).sum(1)/basis.shape[1]))))
        for s in np.unique(state):
            take = state==s
            parts = [np.square(a[take][:,owner[s]==k]).sum(1).mean(0)/basis.shape[1] for k in range(2)]
            for c,channel in enumerate(bank.meta["targets"]):
                energy.append(dict(fold=fold,state=s,channel=channel,n=int(take.sum()),base=total[take,c].mean(),
                                   slot0=parts[0][c],slot1=parts[1][c],outside=outside[take,c].mean()))
            depend.extend(dependence(t,fold,s,a[take],train_a[train_s==s],owner[s],rotations))
    energy,depend = pd.DataFrame(energy),pd.DataFrame(depend)
    energy.to_csv(DEST/"geometry_energy.csv",index=False)
    depend.to_csv(DEST/"geometry_dependence.csv",index=False)
    summary = []
    def summarize(label,rows):
        values = rows[["base","slot0","slot1","outside"]].mul(rows.n,axis=0).sum()/rows.n.sum()
        inside = values.slot0+values.slot1
        summary.append(dict(scope=label,**values,inside=inside,inside_share=inside/values.base,
                            slot0_inside_share=values.slot0/inside))
    summarize("all",energy)
    summarize("excluding_rain_channel",energy[energy.channel!="rain (mm)"])
    for key in ("state","fold","channel"):
        for level,rows in energy.groupby(key):
            summarize(f"{key}={level}",rows)
    summary = pd.DataFrame(summary)
    base = pd.read_csv(OUT/"summary.csv").set_index("arm").loc["base","mse"]
    np.testing.assert_allclose(summary.base.iloc[0],base,rtol=2e-8)
    if max_err>1e-3:
        raise ValueError("Residual energy identity failed")
    summary.to_csv(DEST/"geometry_energy_summary.csv",index=False)
    write(DEST/"geometry_check.json",dict(code=sha("audit_split_geometry.py"),bank=t.identity["bank"],
          parent=bank.meta["source"],verification=parent,gram_max_abs=gram,energy_max_abs_per_origin_channel=max_err,
          random_seed=SEED,draws=DRAWS,channels=len(bank.meta["targets"]),cells=len(depend),
          support=bank.support.tolist(),min_support=bank.meta["min_support"]))
    print(parent,gram,max_err)
    print(summary.head(11).to_string(index=False))
    print(depend.groupby("state")[["owner_cca","random_median_cca","past_pca_cca"]].median())


if __name__=="__main__":
    main()
