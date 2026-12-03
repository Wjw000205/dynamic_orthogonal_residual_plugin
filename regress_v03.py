"""Numerical regressions from actual projected residuals; no test labels in inference."""
import json
import tempfile
from pathlib import Path
import numpy as np
import torch
from experiment import install_geometry
from geometry import Moments
from confirmation import Policy,USAGE,STAGES,preregister,select_frames,confirmed_bank,audit_stage_origins
from time_protocol import validate_stage_targets,make_origin_blocks,make_geometry_holdout
from plugin import Plugin
from settings import Config
from native import write


def checks():
    o=np.arange(10080,10705)
    groups=make_origin_blocks(o,10080,10800,96,96)
    assert np.array_equal(np.concatenate(groups),np.arange(625))
    folds=list(make_geometry_holdout(o,10080,10800,96,96))
    for train,purge,score in folds:
        assert not len(train) or o[train].max()+96<=o[score].min()
    ranges={k:(2000*i,2000*(i+1)) for i,k in enumerate(STAGES)}
    a=ranges["G_confirm"][0]
    origin=np.concatenate([a+b*195+np.arange(100) for b in range(8)])
    j=np.concatenate([np.arange(100)<n for n in [1,99]*4]).astype(int)
    gp=np.full(800,.1)
    gc=gp+np.repeat([10.,-9.]*4,100)*j
    u=np.ones(96)/np.sqrt(96)
    v=(-1.)**np.arange(96)/np.sqrt(96)
    m=u+v
    parent=np.outer(u,u)@m
    child=np.outer(v,v)@m
    rr=((1+96*gp[:,None])*u+(1+96*gc[:,None])*v)/2
    gain=lambda val: (2*rr*val-val**2).mean(1)
    base,g=gain(parent),gain(child)
    usage={k:[[0,100]] for k in USAGE}
    usage["observed_development"]=[[100,200]]
    evidence={}
    with tempfile.TemporaryDirectory() as tmp:
        for risk in ("origin","equal_block"):
            lock=preregister(Path(tmp)/risk,Policy(195,risk_weighting=risk),ranges,96,usage)
            ix={s:np.arange(lo,hi-95,100) for s,(lo,hi) in ranges.items()}
            ix["G_confirm"]=origin
            assert audit_stage_origins(lock,ix)["status"]=="OK"
            res=select_frames(lock,origin,j,base,g)
            assert res["choices"]["1"]["use"]=="parent"
            rr_pos=rr+480*v
            positive_gain=lambda val:(2*rr_pos*val-val**2).mean(1)
            pos=select_frames(lock,origin,j,positive_gain(parent),positive_gain(child))
            assert pos["choices"]["1"]["use"]=="child"
            bank=np.stack([np.outer(u,u),np.outer(v,v)])
            chosen,status=confirmed_bank(bank,json.loads(json.dumps(pos)))
            assert np.allclose(chosen[1],bank[1]) and np.allclose(chosen[0],bank[0])
            np.testing.assert_allclose(positive_gain((chosen[j]@m)).mean(),pos["selected_gain"])
            selected,status=confirmed_bank(bank,json.loads(json.dumps(res)))
            np.testing.assert_allclose(gain(selected[j]@m).mean(),res["selected_gain"])
            actual_gain=gain(np.where(j[:,None],child,parent))
            np.testing.assert_allclose([actual_gain.mean(),(actual_gain-base).mean()],[-4.305,-4.405])
            bad=select_frames(preregister(Path(tmp)/(risk+"bad"),Policy(195),ranges,96),origin,j,base,g)
            assert bad["status"].startswith("BLOCKED")
            evidence[risk]=dict(old_conditional_increment=float(np.mean([np.mean((g-base)[t][j[t]==1]) for t in make_origin_blocks(origin,a,a+2000,96,195)])),
                                old_strategy=float(actual_gain.mean()),repaired=res,positive=pos)
        cfg=Config(min_support=1,prototypes=1)
        p=Plugin(8,[0],cfg=cfg).eval()
        x,b=torch.ones(3,8,1),torch.zeros(3,8,1)
        assert p.stage=="UNFITTED" and not p.gate()
        op=Moments(8,cfg=cfg); op.n=64;op.energy=64;op.ops[0]=np.eye(8)*64
        z=Moments(8,cfg=cfg)
        for on in (True,False):
            install_geometry(p,[op,z],cfg,discovery_id="geometry-fixture")
            p.select([1],[0 if on else 2],[1])
            saved=p.dependency_id(),dict(p.selection),p.stage
            try: install_geometry(p,[],cfg)
            except ValueError: pass
            assert (p.dependency_id(),p.selection,p.stage)==saved
            install_geometry(p,[op,z],cfg,discovery_id="geometry-fixture")
            out=p(x,b)
            assert p.stage=="GEOMETRY_READY_UNSELECTED" and not p.gate() and not out["components"].any() and out["raw_components"].any()
        p.select([1],[0],[1]); path=Path(tmp)/"p.pt";p.save(path)
        assert Plugin.load(path).gate()
        p.q[0,0,0,0]+=.01
        try: p(x,b)
        except ValueError: pass
        else: raise AssertionError("stale gate accepted")
    return dict(block_sizes=[len(g) for g in groups],forward_folds=[[len(t),len(p),len(s)] for t,p,s in folds],
        confirmation=evidence,stage_rollback_and_invalidation="passed",identity_mismatch_rejected=True)

if __name__=="__main__":
    torch.set_num_threads(1)
    write(Path("reports_v03/p0_regressions.json"),checks())
