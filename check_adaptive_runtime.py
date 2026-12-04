"""Replay locked policies on historical selection inputs. No score or evaluation labels."""
from collections import Counter

import torch

from adaptive_data import OUT, PLAN
from replay_adaptive import Archive
from adaptive_policy import FIXED, apply_policy
from adaptive_runtime import load_predictor
from native import sha, write
from oci_runtime import Model
from oci_study import DEVICE, read
from select_adaptive import verify
from train_adaptive import coefficients, load_head
from train_weather_split import anchor_path
from weather_roll_data import BANK


TOL = 2e-6


def check_batch(folder, seed, x, b, g):
    plans = read(folder/"plans.json")["policies"]
    anchor = Model.load(anchor_path(seed)).to(DEVICE).eval()
    channels, targets = anchor.spec.channels, anchor.spec.targets
    z = anchor.encoder(x,b)
    values = {k:coefficients(load_head(folder/(k+".pt"),DEVICE),k,z,b,g) for k in FIXED}
    errors = {}
    counts = Counter()

    def compare(field, actual, expected):
        torch.testing.assert_close(actual,expected,atol=TOL,rtol=TOL)
        errors[field] = max(errors.get(field,0.), (actual-expected).abs().max().item())

    for name,plan in plans.items():
        runtime = load_predictor(folder,anchor_path(seed),BANK,name,DEVICE)
        out = runtime.predict(x,b,channels,targets,True)
        expected = apply_policy(plan,g,values)
        compare("coefficients",out["final_coefficients"],expected)
        compare("prediction",out["prediction"],b+g.columns()@expected)
        compare("reconstruction",out["prediction"],b+out["component_predictions"].sum(1))
        assert torch.equal(g.state,out["state"])

        # Permute input and output schemas independently. Runtime follows B order.
        order = list(range(1,len(targets)))+[0]
        swapped = runtime.predict(x.flip(-1),b[...,order],channels[::-1],
                                  tuple(targets[j] for j in order),True)
        for field in ("prediction","component_predictions","final_coefficients"):
            compare("reordered_"+field,swapped[field],out[field][...,order])
        assert torch.equal(swapped["enabled"],out["enabled"]) and swapped["experts"]==out["experts"]

        off = out["active_K"]==0
        full = (out["active_K"]==out["K"]) & ~off
        assert torch.equal(out["prediction"][off],b[off])
        assert not out["component_predictions"][~out["enabled"]].any()
        assert torch.equal(out["active_K"],out["enabled"].sum(1))
        for i,state in enumerate(g.state.tolist()):
            groups = plan["states"][str(state)]["groups"]
            assert len(groups)==int(out["K"][i])
            for key,choice in groups.items():
                assert out["experts"][i][int(key)]==choice["expert"]
                assert bool(out["enabled"][i,int(key)])==choice["enabled"]
        counts.update(all_off=int(off.sum()),all_on=int(full.sum()),partial=int((~off & ~full).sum()))
    return dict(fold=folder.parent.name,seed=seed,n_policies=len(plans),n_select=len(x),
                policy_origin_counts=dict(counts),max_abs=errors)


@torch.inference_mode()
def main():
    if not __debug__:
        raise RuntimeError("Checks require assertions")
    torch.set_num_threads(1)
    lock = OUT/"policy_lock.json"
    verify(lock)
    t = Archive()
    rows = []
    for path in sorted(OUT.glob("2021-*/windows.json")):
        fold = path.parent.name
        select = t.indices(fold,"select")
        x,b,_,g = t.batch(select[::16])
        for seed in PLAN["seeds"]:
            rows.append(check_batch(OUT/fold/str(seed),seed,x,b,g))
    totals = sum((Counter(r["policy_origin_counts"]) for r in rows), Counter())
    assert min(totals[k] for k in ("all_off","partial","all_on"))>0
    maxima = {k:max(r["max_abs"][k] for r in rows) for k in rows[0]["max_abs"]}
    code = {k:sha(k) for k in ("check_adaptive_runtime.py","adaptive_runtime.py","adaptive_policy.py")}
    result = dict(status="passed",sample="select[::16] in locked monthly windows, labels unused",
                  lock_sha=sha(lock),code=code,
                  torch=str(torch.__version__),device=str(x.device),dtype=str(b.dtype),atol=TOL,rtol=TOL,
                  policy_origin_counts=dict(totals),max_abs=maxima,rows=rows)
    write(OUT/"runtime_check.json",result)
    print(totals,maxima)


if __name__=="__main__":
    main()
