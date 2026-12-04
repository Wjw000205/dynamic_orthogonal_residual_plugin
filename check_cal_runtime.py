"""Replay locked v3 predictions using pre-month X and B only. Never read evaluation labels."""
from collections import Counter

import numpy as np
import torch

from cal_data import PLAN,ROOT,Timeline
from cal_runtime import FIELDS,load_predictor
from native import sha,write
from orthogonal_bands import cosine_basis
from soft_runtime import Maps as SoftMaps
from train_gain import verify


@torch.inference_mode()
def check(folder,x,b,labels):
    model = load_predictor(folder,device="cpu")
    plans = model.manifest["plans"]
    experts = model.experts(x,b)
    peak = {}
    counts = Counter()

    def compare(key,actual,expected,atol=1e-9):
        torch.testing.assert_close(actual,expected,atol=atol,rtol=0.)
        peak[key] = max(peak.get(key,0.),float((actual-expected).abs().max()))

    dct = cosine_basis(96)
    for arm,reference in (("cal","soft"),("cal_fixed","soft_fixed"),("cal_ridge","soft_ridge")):
        p = model if arm=="cal" else load_predictor(folder,arm=arm,device="cpu")
        out = p.predict(x,b,labels,labels,True)
        parts = out["component_predictions"]
        compare("reconstruction",out["prediction"],b.double()+parts.sum(1))
        compare("plain",out["prediction"],p.predict(x,b,labels,labels),0.)
        compare("strength",out["alpha"],out["alpha_before"]*out["attenuation"],1e-12)
        assert torch.equal(out["has_calibration"],out["ranks"]>0)
        # Cross-check the v2 arm using the old map compiler and exactly the same raw experts.
        old = SoftMaps({reference:plans[reference]},"cpu")
        assert torch.equal(old.owner,p.maps.owner) and torch.equal(old.q,p.maps.q)
        compare("precalibration_alpha",out["alpha_before"].gather(1,out["owner"]),old.alpha[0],1e-10)
        old_output = load_predictor(folder,arm=reference).predict(x,b,labels,labels)
        compare("old_arm",old_output,b.double()+old.synthesize(old.coefficients(experts))[:,0].mT,0.)
        for c,target in enumerate(out["plans"]):
            q = dct.clone()
            q[:,:8] = dct[:,:8]@torch.tensor(target["q"],dtype=dct.dtype)
            compare("basis_gram",q.T@q,torch.eye(96,dtype=dct.dtype))
            h = parts[:,:,:,c]
            gram = h@h.mT
            compare("component_inner_product",gram,torch.diag_embed(gram.diagonal(dim1=1,dim2=2)))
            groups = target["groups"]
            if len(groups)!=int(out["K"][c]) or sum(len(g["cols"]) for g in groups)!=96:
                raise ArithmeticError("Wrong component ownership")
            for k,g in enumerate(groups):
                cols = g["cols"]
                prior = plans[reference][c]["groups"][k]
                if prior["action"]!=g["action"] or prior["cols"]!=cols:
                    raise ArithmeticError("Readout or geometry changed during calibration")
                for name in FIELDS:
                    if float(out[name][c,k])!=g[name]:
                        raise ArithmeticError("Diagnostic field mismatch")
                # Time-domain synthesis and direct projection avoid using the runtime gather.
                prediction = experts[:,c,g["action"]]@dct.T
                raw = prediction@q[:,cols]
                scaled = raw*prior["alpha"]*g["attenuation"]
                compare("raw",out["raw_coefficients"][:,cols,c],raw)
                compare("scaled",out["final_coefficients"][:,cols,c],scaled)
                compare("parts",h[:,k],scaled@q[:,cols].T)
                if not g["enabled"]:
                    compare("closed",h[:,k],torch.zeros_like(h[:,k]),0.)
                if arm=="cal":
                    counts["zero" if g["alpha"]==0 else "partial" if g["alpha"]<1 else "full"]+=1
                    counts["attenuated"]+=int(g["alpha"]<prior["alpha"])
            if len(groups)<h.size(1):
                compare("padding",h[:,len(groups):],torch.zeros_like(h[:,len(groups):]),0.)
            if not out["enabled"][c].any():
                compare("closed_prediction",out["prediction"][:,:,c],b.double()[:,:,c],0.)

        order = list(range(5,len(labels)))+list(range(5))
        alt = p.predict(x.flip(2),b[:,:,order],labels[::-1],[labels[j] for j in order],True)
        for key in ("base_prediction","prediction","component_predictions","raw_coefficients","final_coefficients"):
            compare("reordered",alt[key],out[key][...,order],0.)
        for key in (*FIELDS,"has_calibration","owner","K","ranks","alpha","enabled","active_K","active_rank"):
            assert torch.equal(alt[key],out[key][order])
        if alt["plans"]!=[out["plans"][j] for j in order]:
            raise ArithmeticError("Plan order mismatch")

    return dict(fold=folder.parent.name,seed=int(folder.name),inputs=len(x),counts=dict(counts),max_abs=peak)


@torch.inference_mode()
def main():
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    torch.set_num_threads(1)
    verify(ROOT/"training_lock.json")
    verify(ROOT/"calibrator_lock.json")
    lock = ROOT/"policy_lock.json"
    verify(lock)
    t = Timeline()
    rows = []
    device = next(t.base.parameters()).device
    for fold in PLAN["months"]:
        ids = t.windows(fold)["fit"]
        ix = ids[np.linspace(0,len(ids)-1,min(12,len(ids)),dtype=int)]
        x = torch.from_numpy(t.series[ix[:,None]+np.arange(-336,0)])
        b = t.base(x.to(device)).cpu()
        for seed in PLAN["seeds"]:
            rows.append(check(ROOT/fold/str(seed),x,b,t.channels))
        print(fold,flush=True)
    counts = sum((Counter(r["counts"]) for r in rows),Counter())
    maxima = {k:max(r["max_abs"].get(k,0.) for r in rows)
              for k in set().union(*(r["max_abs"].keys() for r in rows))}
    sources = {k:sha(k) for k in ("check_cal_runtime.py","cal_runtime.py","soft_runtime.py",
                                     "gain_runtime.py","gain_heads.py","orthogonal_bands.py")}
    write(ROOT/"runtime_check.json",dict(status="passed",policy_lock=sha(lock),code=sources,
          torch=str(torch.__version__),device="cpu",base_device=str(device),
          sample="Up to 12 historical fit inputs per fold; X,B only",
          calibrated_arms=["cal","cal_fixed","cal_ridge"],reference_arms=["soft","soft_fixed","soft_ridge"],
          atol=1e-9,rtol=0.,dynamic_counts=dict(counts),max_abs=maxima,rows=rows))
    print(counts,maxima)


if __name__=="__main__":
    main()
