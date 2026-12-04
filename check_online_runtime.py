"""Independent event-by-event replay against locked batch scores, including a calendar gap."""
from collections import deque
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import torch

from native import sha, write
from online_data import PLAN,ROOT,Timeline
from online_runtime import ONLINE,load_predictor
from train_gain import verify

CASES = {"2025-01":(193,list(ONLINE)), "2025-06":(721,["online","online_ridge"])}
# DLinear executes in its original batch environment. FP32 neural experts change
# reduction order in single-origin CPU replay. Compare strengths on their [0,1]
# scale and allow scores a relative tolerance plus a small floor near zero.
TOL = dict(alpha=(2e-5,0.), mass=(1e-12,0.), risk=(1e-7,2e-5), reconstruction=(1e-10,0.))


def check(t,ids,x,b,folder,arm,panel,trace,resume):
    ticks = t.ticks[ids]
    p = load_predictor(folder,arm)
    cols = ["mse","mae","no_rain_mse","no_rain_mae"]
    ref = panel.loc[panel.arm==arm].set_index("origin").loc[ticks,cols]
    if not np.array_equal(ref.index.to_numpy(),ticks):
        raise AssertionError("Expected exactly one paired score per origin")
    sparse = {int(v):i for i,v in enumerate(trace["ticks"]) if v <= ticks[-1]}
    keep = [i for i,name in enumerate(t.channels) if name!="rain (mm)"]
    peak = {}

    def compare(name,value,reference,kind=None):
        atol,rtol = TOL[kind or name]
        if not np.isfinite(value).all() or not np.isfinite(reference).all():
            raise ValueError(f"Nonfinite {name}")
        np.testing.assert_allclose(value,reference,atol=atol,rtol=rtol,
                                   err_msg=f"{folder} {arm} {tick} {name}")
        peak[name] = max(peak.get(name,0.),float(np.max(np.abs(value-reference))))

    issued = deque()
    settled = 0
    for i,tick in enumerate(ticks):
        if i==96:
            p.save_state(resume)
            p = load_predictor(folder,arm).load_state(resume)
        while issued and ticks[issued[0]]+96<=tick:
            j = issued.popleft()
            y = t.series[ids[j]:ids[j]+96].copy()
            p.settle(ticks[j],y,t.channels,available_at=ticks[j]+96)
            settled += 1
        out = p.predict(tick,x[i],b[i],t.channels,t.channels,True)
        issued.append(i)
        matured = ticks[:i][ticks[:i]+96<=tick]
        expected = np.exp2(-(tick-matured-96)/288).sum()/96
        compare("mass",out["mass"],expected)
        if tick in sparse:
            k = sparse.pop(tick)
            compare("trace_mass",out["mass"],trace["mass"][k],"mass")
            compare("alpha",out["alpha"][:,:8].numpy(),trace[arm][k])
        if not torch.equal(out["alpha"][:,8:],out["prior"][:,8:]):
            raise AssertionError("High band changed")
        compare("reconstruction",out["prediction"].numpy(),
                (out["base_prediction"]+out["component_predictions"].sum(1)).numpy())
        # Read the current future strictly after prediction. Only the settle()
        # loop above feeds labels back to the predictor.
        err = out["prediction"][0].numpy()-t.series[ids[i]:ids[i]+96]
        values = [np.mean(err**2),np.mean(np.abs(err)),
                  np.mean(err[:,keep]**2),np.mean(np.abs(err[:,keep]))]
        for name,actual,reference in zip(cols,values,ref.iloc[i].to_numpy()):
            compare(name,actual,reference,"risk")
    if sparse or "alpha" not in peak:
        raise AssertionError("Missing trace comparison")
    return dict(month=folder.parent.name,seed=int(folder.name),arm=arm,origins=len(ids),
                first=int(ticks[0]),last=int(ticks[-1]),settled=settled,
                missing_ticks=int(ticks[-1]-ticks[0]+1-len(ticks)),
                trace_points=int((trace["ticks"]<=ticks[-1]).sum()),max_abs=peak)


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    verify(ROOT/"training_lock.json")
    verify(ROOT/"policy_lock.json")
    t = Timeline()
    device = next(t.base.parameters()).device
    files = {str(ROOT/"policy_lock.json"):sha(ROOT/"policy_lock.json")}
    rows = []
    with TemporaryDirectory() as tmp:
        for month,(n,arms) in CASES.items():
            scorefile = ROOT/month/"origins.csv.gz"
            files[str(scorefile.as_posix())] = sha(scorefile)
            panel = pd.read_csv(scorefile)
            full = t.windows(month)["evaluation"]
            ids = full[:n]
            if len(ids)!=n:
                raise ValueError("Insufficient replay inputs")
            # Match the base model batch shape even on a partial replay prefix.
            blocks = full[:64*((n+63)//64)]
            x = torch.from_numpy(t.series[blocks[:,None]+np.arange(-336,0)])
            b = torch.cat([t.base(v.to(device)).cpu() for v in x.split(64)])
            for seed in PLAN["seeds"]:
                folder = ROOT/month/str(seed)
                tracefile = folder/"trace.npz"
                files[tracefile.as_posix()] = sha(tracefile)
                with np.load(tracefile) as data:
                    trace = dict(data)
                for arm in arms:
                    row = check(t,ids,x,b,folder,arm,panel.loc[panel.seed==seed],trace,Path(tmp)/"state.pt")
                    rows.append(row)
                    print(month,seed,arm,row["max_abs"],flush=True)
    sources = {name:sha(name) for name in ("check_online_runtime.py","online_runtime.py",
              "online_policy.py","score_online.py","online_data.py","gain_heads.py","gain_runtime.py",
              "cal_runtime.py","soft_runtime.py","orthogonal_bands.py")}
    maxima = {k:max(r["max_abs"][k] for r in rows) for k in rows[0]["max_abs"]}
    write(ROOT/"runtime_check.json",dict(status="passed",torch=str(torch.__version__),
          base_device=str(device),plugin_device="cpu",restore_before_index=96,
          tolerance_atol_rtol=TOL,files=files,sources=sources,rows=rows,max_abs=maxima))
    print(maxima)


if __name__=="__main__":
    main()
