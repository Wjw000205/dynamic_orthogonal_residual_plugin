"""Compare all policies with the same 2024 hindsight envelope. No fitting."""
import numpy as np
import pandas as pd

from native import sha, write
from summarize_cal import ROOT, SOURCES, read, verify


def table(name):
    return pd.read_csv(ROOT / (name + ".csv"))


def capture(score, bounds, keys):
    idx = ["scope"] + keys
    b = bounds.query("pool == 'soft'")
    x = score.merge(b[idx+["base","lower","upper","n"]], on=idx, validate="many_to_one")
    if len(x) != len(score) or (x.n != x.n_origins).any() or (x.lower <= 0).any():
        raise ValueError("Incompatible envelopes")
    np.testing.assert_allclose(x.base - x.mse, x.base_mse_gain, atol=1e-12)
    if (x.base_mse_gain > x.upper + 1e-10).any():
        raise ValueError("Gain exceeds certificate")
    for name, gain in [("capture_pct",x.base_mse_gain), ("vs_dynamic_pp",x.soft_mse_gain),
                       ("vs_ridge_pp",x.soft_ridge_mse_gain)]:
        u, v = 100*gain/x.lower, 100*gain/x.upper
        x[name+"_min"], x[name+"_max"] = np.minimum(u,v), np.maximum(u,v)
    rows = []
    for arm, source in SOURCES.items():
        y = x[x.arm == arm].merge(x.loc[x.arm == source,idx+["base_mse_gain","mse"]],
                                  on=idx, suffixes=("", "_old"), validate="one_to_one")
        delta = y.mse_old-y.mse
        y["source"], y["delta"] = source, delta
        for col, offset in [("increase_pp",0.), ("remaining_closed_pct",y.base_mse_gain_old)]:
            a, b = 100*delta/(y.lower-offset), 100*delta/(y.upper-offset)
            y[col+"_min"], y[col+"_max"] = np.minimum(a,b), np.maximum(a,b)
        rows.append(y)
    return x, pd.concat(rows,ignore_index=True)


def sensitivity():
    # Post-hoc descriptive sensitivity to calendar composition, conditional on trained models.
    df = table("by_fold")
    rows = []
    for scope, part in df.groupby("scope"):
        frame = part.pivot(index="fold",columns="arm",values="mse")
        weights = part[part.arm=="base"].set_index("fold").n_origins.reindex(frame.index)
        for arm, ref in [*SOURCES.items(), ("cal","base"), ("cal_ridge","base"),
                         ("cal","constant"), ("cal","cal_fixed"), ("cal","soft_ridge")]:
            delta = frame[ref]-frame[arm]
            weighted = delta*weights
            for f in frame.index:
                rows.append(dict(scope=scope,arm=arm,reference=ref,fold=f,monthly_gain=delta[f],
                    contribution=weighted[f]/weights.sum(),
                    excluding_month=(weighted.sum()-weighted[f])/(weights.sum()-weights[f]),
                    equal_month_mean=delta.mean()))
    return pd.DataFrame(rows)


def main():
    verify(ROOT/"summary_lock.json")
    for path, digest in read(ROOT/"ceiling_check.json")["files"].items():
        if sha(ROOT/path)!=digest:
            raise ValueError("Certificate file changed "+path)
    files = {}
    def save(name, frame):
        p = ROOT/(name+".csv")
        frame.to_csv(p,index=False)
        files[p.as_posix()] = sha(p)
    for name, bounds, keys in [("summary","summary",[]), ("by_seed","by_seed",["seed"]),
                                ("by_fold_seed","monthly",["fold","seed"])]:
        scores, gains = capture(table(name),table("ceiling_"+bounds),keys)
        save("capture_"+name,scores)
        save("improvement_"+name,gains)
    save("leave_month_out",sensitivity())
    write(ROOT/"capture_lock.json",dict(summary=sha(ROOT/"summary_lock.json"),
          certificate=sha(ROOT/"ceiling_check.json"),source=sha(__file__),files=files))


if __name__=="__main__":
    main()
