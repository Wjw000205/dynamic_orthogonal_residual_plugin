"""Replay saved shrinkage on historical X,B only and compare explicit time-domain projectors."""
from collections import Counter

import numpy as np
import torch

from gain_runtime import Maps as BinaryMaps
from native import sha,write
from orthogonal_bands import cosine_basis
from soft_data import PLAN,ROOT,Timeline
from soft_runtime import load_predictor
from train_gain import verify


def verify_shrinkage(folder,plan):
    """Rebuild candidate scores from per-period traces, then pool scalar evidence."""
    months = PLAN["warm"]+PLAN["months"]
    i = months.index(folder.parent.name)
    periods = []
    for age in range(4):
        path = ROOT/months[i-age]/folder.name/"calibration.npz"
        with np.load(path) as data:
            for j,n in enumerate(data["support"][:4]):
                if n:
                    periods.append((age,j,n*(1. if not age else .7**(age-1)),
                                    {k:data[k][j] for k in ("low","high","power_low","power_high")}))
    mass = sum(w for age,_,w,_ in periods if age)
    fraction = 5./max(5.,mass)
    peak = dict(match_regret=0.,alpha_error=0.)
    for c,t in enumerate(plan):
        q = np.asarray(t["q"])
        for g in t["groups"]:
            sums = np.zeros((2,2,7))
            weights = np.zeros(2)
            low = [j for j in g["cols"] if j<8]
            high = [j-8 for j in g["cols"] if j>=8]
            projector = q[:,low]@q[:,low].T
            for age,j,w,stats in periods:
                vals = np.array([(stats[p+"low"][c]*projector).sum((1,2))
                                 +stats[p+"high"][c][:,high].sum(1) for p in ("","power_")])
                weight = w*(fraction if age else 1.)
                sums[1] += vals*weight
                weights[1] += weight
                if age or j<3:
                    sums[0] += vals*weight
                    weights[0] += weight
            sums /= np.where(weights>0,weights,1.)[:,None,None]
            d = sums[:,0]
            v = np.maximum(0.,sums[:,1])
            corr = (d+v)/2.
            alpha = np.clip(np.divide(corr,v,out=np.zeros_like(v),where=v>1e-18),0.,1.)
            score = 2*alpha*corr-alpha**2*v
            action = g["action"]
            peak["match_regret"] = max(peak["match_regret"],float(score[0].max()-score[0,action]))
            peak["alpha_error"] = max(peak["alpha_error"],abs(float(alpha[1,action])-g["alpha"]))
    if peak["match_regret"]>1e-10 or peak["alpha_error"]>1e-8:
        raise ArithmeticError(f"Failed historical scalar reconstruction: {peak}")
    return peak


@torch.inference_mode()
def check(folder,x,b,labels,base_sha):
    model = load_predictor(folder)
    if model.manifest["base"]!=base_sha:
        raise ValueError("Unexpected base checkpoint")
    out = model.predict(x,b,labels,labels,True)
    errors = verify_shrinkage(folder,model.plan)
    counts = Counter()
    def compare(key,actual,expected,atol=1e-9):
        torch.testing.assert_close(actual,expected,atol=atol,rtol=0.)
        errors[key] = max(errors.get(key,0.),float((actual-expected).abs().max()))

    parts = out["component_predictions"]
    compare("reconstruction",out["prediction"],b.double()+parts.sum(1))
    compare("plain",out["prediction"],model.predict(x,b,labels,labels),0.)
    experts = model.experts(x,b)
    dct = cosine_basis(96)
    for c,plan in enumerate(out["plans"]):
        q = dct.clone()
        q[:,:8] = dct[:,:8]@torch.tensor(plan["q"],dtype=dct.dtype)
        compare("orthogonal",q.T@q,torch.eye(96,dtype=dct.dtype))
        groups = plan["groups"]
        rank = [len(g["cols"]) for g in groups]
        enabled = [g["alpha"]>0 for g in groups]
        if int(out["K"][c])!=len(rank) or sum(rank)!=96 or int(out["active_K"][c])!=sum(enabled):
            raise ArithmeticError("Incorrect component count")
        if int(out["active_rank"][c])!=sum(r for r,on in zip(rank,enabled) if on):
            raise ArithmeticError("Incorrect active rank")
        for k,g in enumerate(groups):
            cols = g["cols"]
            scale = float(g["alpha"])
            if int(out["ranks"][c,k])!=len(cols) or not (out["owner"][c,cols]==k).all():
                raise ArithmeticError("Incorrect column ownership")
            if float(out["alpha"][c,k])!=scale or bool(out["enabled"][c,k])!=(scale>0):
                raise ArithmeticError("Incorrect alpha or enabled")
            counts["zero" if scale==0 else "full" if scale==1 else "partial"] += 1
            if scale==0 and g["action"]:
                counts["nonzero_action_shrunk_to_zero"] += 1
            # Explicit time-axis projection uses the stored rotation and raw expert only.
            raw = (experts[:,c,g["action"]]@dct.T)@q[:,cols]
            compare("raw",out["raw_coefficients"][:,cols,c],raw)
            compare("scaled",out["final_coefficients"][:,cols,c],scale*raw,1e-9 if scale else 0.)
            compare("parts",parts[:,k,:,c],scale*raw@q[:,cols].T,1e-9 if scale else 0.)
        if len(groups)<parts.size(1):
            padding = parts[:,len(groups):,:,c]
            compare("padding",padding,torch.zeros_like(padding),0.)
        if not any(enabled):
            compare("closed_prediction",out["prediction"][:,:,c],b.double()[:,:,c],0.)

    idx = list(range(7,len(labels)))+list(range(7))
    altered = model.predict(x.flip(2),b[:,:,idx],labels[::-1],[labels[j] for j in idx],True)
    for k in ("base_prediction","prediction","component_predictions","raw_coefficients","final_coefficients"):
        compare("reordered_"+k,altered[k],out[k][...,idx],0.)
    for k in ("owner","K","ranks","alpha","enabled","active_K","active_rank"):
        torch.testing.assert_close(altered[k],out[k][idx],atol=0,rtol=0)
    if altered["plans"]!=[out["plans"][j] for j in idx]:
        raise ArithmeticError("Wrong plan order")
    for arm in ("dynamic","fixed","no_gate","fixed_no_gate"):
        old = BinaryMaps({arm:model.manifest["plans"][arm]},"cpu")
        expected = b.double()+old.synthesize(old.coefficients(experts))[:,0].mT
        actual = load_predictor(folder,arm=arm).predict(x,b,labels,labels)
        compare("binary_"+arm,actual,expected,0.)
    return dict(fold=folder.parent.name,seed=int(folder.name),inputs=len(x),counts=dict(counts),max_abs=errors)


def main():
    torch.set_num_threads(1)
    verify(ROOT/"training_lock.json")
    lock = ROOT/"policy_lock.json"
    verify(lock)
    timeline = Timeline()
    rows = []
    for fold in PLAN["months"]:
        # No evaluation inputs or labels. Only X and B are passed to deployment.
        ids = timeline.windows(fold)["fit"]
        ix = ids[np.linspace(0,len(ids)-1,min(12,len(ids)),dtype=int)]
        x,b,_ = timeline.batch(ix)
        for seed in PLAN["seeds"]:
            rows.append(check(ROOT/fold/str(seed),x.cpu(),b.cpu(),timeline.channels,timeline.identity["base_checkpoint"]))
        print(fold,flush=True)
    counts = sum((Counter(r["counts"]) for r in rows),Counter())
    maxima = {}
    for r in rows:
        for k,v in r["max_abs"].items():
            maxima[k] = max(maxima.get(k,0.),v)
    sources = {k:sha(k) for k in ("check_soft_runtime.py","soft_runtime.py","gain_runtime.py","gain_heads.py")}
    write(ROOT/"runtime_check.json",dict(status="passed",policy_lock=sha(lock),code=sources,
          torch=str(torch.__version__),device="cpu",sample="Up to 12 evenly spaced fit inputs per fold, no labels used",
          atol=1e-9,rtol=0.,alpha_atol=1e-8,match_regret_atol=1e-10,
          counts=dict(counts),max_abs=maxima,rows=rows))
    print(counts,maxima)


if __name__=="__main__":
    main()
