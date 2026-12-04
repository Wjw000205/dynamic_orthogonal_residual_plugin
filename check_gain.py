"""Replay deployed gain-bank policies on historical windows and independently refit DCT4."""
from collections import Counter

import numpy as np
import torch

from fit_weather_moment_ridge import fit as old_fit
from gain_data import PLAN, ROOT, Timeline
from gain_runtime import load_predictor
from native import sha, write
from oci_study import read
from orthogonal_bands import cosine_basis
from train_gain import verify
from weather_moment_ridge import predict as old_predict


class Historical:
    """Translate only the archived fit and legacy indices for the original DCT4 trainer."""
    def __init__(self, timeline):
        self.timeline = timeline
        self.bank = timeline.bank

    def indices(self, fold, part):
        ticks = read(ROOT/fold/"windows.json")[{"fit":"fit","select":"legacy"}[part]]
        indices = np.searchsorted(self.timeline.ticks,ticks)
        np.testing.assert_array_equal(self.timeline.ticks[indices],ticks)
        return indices

    def batch(self, ids):
        x,b,y = self.timeline.batch(ids)
        return x,b,y,None


def check(errors, key, a, b, atol=1e-9):
    torch.testing.assert_close(a,b,atol=atol,rtol=0)
    errors[key] = max(errors.get(key,0.),float((a-b).abs().max()))


def replay(folder,x,b,labels,legacy_reference,legacy_choices):
    predictor = load_predictor(folder,device="cpu")
    result = predictor.predict(x,b,labels,labels,True)
    errors = {}
    counts = Counter()
    delta = result["component_predictions"]
    check(errors,"reconstruction",result["prediction"],b.double()+delta.sum(1))
    check(errors,"plain",result["prediction"],predictor.predict(x,b,labels,labels),0.)
    # Read each physical projector from the manifest and multiply independently of Maps.
    basis = cosine_basis(96)
    expert = predictor.experts(x,b)
    for c,plan in enumerate(result["plans"]):
        q = basis.clone()
        q[:,:8] = basis[:,:8]@torch.tensor(plan["q"],dtype=basis.dtype)
        check(errors,"orthogonality",q.T@q,torch.eye(96,dtype=q.dtype))
        groups = plan["groups"]
        ranks = [len(g["cols"]) for g in groups]
        enabled = [g["enabled"] for g in groups]
        if (int(result["K"][c])!=len(groups) or sum(ranks)!=96
                or int(result["active_K"][c])!=sum(enabled)
                or int(result["active_rank"][c])!=sum(r for r,e in zip(ranks,enabled) if e)):
            raise ArithmeticError("Group or rank counts disagree with manifest")
        counts["closed" if not any(enabled) else "open" if all(enabled) else "partial"] += 1
        for k,g in enumerate(groups):
            cols = g["cols"]
            if (int(result["ranks"][c,k])!=len(cols) or bool(result["enabled"][c,k])!=g["enabled"]
                    or not (result["owner"][c,cols]==k).all()):
                raise ArithmeticError("Incorrect ownership, rank or gate")
            expected = torch.zeros_like(delta[:,k,:,c])
            if g["enabled"]:
                raw = expert[:,c,g["action"]]@basis.T
                expected = (raw@q[:,cols])@q[:,cols].T
            check(errors,"projected_parts",delta[:,k,:,c],expected,1e-9 if g["enabled"] else 0.)
        if len(groups)<delta.size(1):
            padding = delta[:,len(groups):,:,c]
            check(errors,"padding",padding,torch.zeros_like(padding),0.)
        if not any(enabled):
            check(errors,"all_off",result["prediction"][:,:,c],b.double()[:,:,c],0.)
    order = list(range(3,len(labels)))+[0,1,2]
    swapped = predictor.predict(x.flip(-1),b[:,:,order],labels[::-1],[labels[j] for j in order],True)
    for key in ("prediction","component_predictions","final_coefficients"):
        check(errors,"reordered_"+key,swapped[key],result[key][...,order],0.)
    for key in ("owner","ranks","K","active_K","enabled","active_rank"):
        torch.testing.assert_close(swapped[key],result[key][order],atol=0,rtol=0)
    if swapped["plans"]!=[result["plans"][j] for j in order]:
        raise ArithmeticError("Reordered plan mismatch")
    old = load_predictor(folder,arm="legacy_fixed4",device="cpu")
    check(errors,"legacy_fixed4",old.predict(x,b,labels,labels),legacy_reference)
    for c,plan in enumerate(old.plan):
        low = [g for g in plan["groups"] if g["band"]=="low"]
        if [(g["cols"],g["action"]) for g in low]!=legacy_choices[c]:
            raise ArithmeticError("DCT4 choice differs from original refit")
    return dict(month=folder.parent.name,seed=int(folder.name),inputs=len(x),
                target_gate_counts=dict(counts),max_abs=errors)


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    lock = ROOT/"policy_lock.json"
    verify(ROOT/"training_lock.json")
    verify(lock)
    t = Timeline()
    rows = []
    for fold in PLAN["months"]:
        # Labels are used only inside the original fit and legacy selection weeks.
        model,choices = old_fit(Historical(t),fold,dct_control=True)
        labels = t.channels
        expected = [[] for _ in labels]
        cols = {"dc":[0],"first":[1],"second":[2],"rest":list(range(3,8))}
        for row in choices:
            if row["arm"]=="dct_four":
                action = [100.,10.,1.,.1].index(row["ridge"])+1 if row["enabled"] else 0
                expected[labels.index(row["channel"])].append((cols[row["group"]],action))
        ids = Historical(t).indices(fold,"select")
        sample = ids[np.linspace(0,len(ids)-1,12,dtype=int)]
        x,b,_ = t.batch(sample)
        reference = old_predict(model["dct_four"],x,b,labels,labels).cpu()
        for seed in PLAN["seeds"]:
            rows.append(replay(ROOT/fold/str(seed),x.cpu(),b.cpu(),labels,reference,expected))
        print(fold,flush=True)
    counts = sum((Counter(row["target_gate_counts"]) for row in rows),Counter())
    if not counts["closed"] or not counts["partial"]:
        raise ArithmeticError("Historical replay did not exercise closed and partial target gates")
    maxima = {}
    for row in rows:
        for key,v in row["max_abs"].items():
            maxima[key] = max(maxima.get(key,0.),v)
    code = {f:sha(f) for f in ("check_gain.py","gain_runtime.py","gain_heads.py","gain_policy.py",
                              "fit_weather_moment_ridge.py","weather_moment_ridge.py")}
    write(ROOT/"runtime_check.json",dict(status="passed",policy_lock=sha(lock),code=code,
          torch=str(torch.__version__),runtime="cpu",legacy_refit_device=str(x.device),
          sample="12 evenly spaced historical legacy inputs per month, all seeds",
          atol=1e-9,rtol=0.,exact=["all_off","padding","plain","reordered fields","disabled groups","DCT4 choices"],
          target_gate_counts=dict(counts),max_abs=maxima,rows=rows))
    print(counts,maxima)


if __name__=="__main__":
    main()
