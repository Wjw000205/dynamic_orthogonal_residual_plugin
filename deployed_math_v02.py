"""Validate the actual rounded float32 output, separately from float64 score accounting."""
import copy
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from experiment import batches
from geometry import descriptors
from native import write
from plugin import Plugin
from study_v02 import load_data,DEST,MODELS,DEVICE


@torch.inference_mode()
def main():
    rows=[]
    for model in MODELS:
        _,meta,ds=load_data(model)
        for path in sorted((DEST/"runs"/model).glob("*/*/*/plugin.pt")):
            p=Plugin.load(path,expected=meta).to(DEVICE)
            q=copy.deepcopy(p)
            rng=np.random.default_rng(711)
            orth,structure=0.,0.
            for j,frame in enumerate(q.q):
                active=[]
                for k,u in enumerate(frame):
                    rank=int(q.mask[j,k].sum())
                    if rank:
                        v=u[:,:rank]
                        a=v.cpu().numpy().copy()
                        rot=np.linalg.qr(rng.normal(size=(rank,rank)))[0]
                        v.copy_(v@torch.tensor(rot,device=DEVICE,dtype=v.dtype))
                        active.append(a)
                        da,db=descriptors(a),descriptors(v.cpu().numpy())
                        for key in ("coverage","roughness","bands"):
                            structure=max(structure,float(np.max(np.abs(np.asarray(da[key])-db[key]))))
                if active:
                    u=np.column_stack(active).astype("float64")
                    orth=max(orth,float(np.linalg.norm(u.T@u-np.eye(u.shape[1]))))
            errors=dict(raw_identity=0.,gated_identity=0.,raw_deletion=0.,gated_deletion=0.,rotation=0.,cross_inner=0.)
            for idx,(x,b,y,o) in enumerate(batches(ds["test"],cfg=p.cfg)):
                out=p(x,b)
                if idx==0:
                    rotated=q(x,b)
                    errors["rotation"]=float((rotated["raw_components"]-out["raw_components"]).abs().max())
                    torch.testing.assert_close(p(x[:1],b[:1])["prediction"],out["prediction"][:1],atol=2e-5,rtol=2e-5)
                r=y.double()-b.double()
                for mode,prefix in (("raw","raw_"),("gated","")):
                    d=out[prefix+"components"].double()
                    pred=out[prefix+"prediction"].double()
                    e=y.double()-pred
                    g=(2*r[:,None]*d-d.square()).mean((2,3))
                    actual=(r.square()-e.square()).mean((1,2))
                    deleted=((e[:,None]+d).square()-e[:,None].square()).mean((2,3))
                    errors[mode+"_identity"]=max(errors[mode+"_identity"],float((g.sum(1)-actual).abs().max()))
                    errors[mode+"_deletion"]=max(errors[mode+"_deletion"],float((deleted-g).abs().max()))
                    for k in (1,2):
                        for l in range(k):
                            errors["cross_inner"]=max(errors["cross_inner"],float((d[:,k]*d[:,l]).mean((1,2)).abs().max()))
            assert max(errors.values())<3e-5 and orth<1e-5 and structure<1e-5,(path,errors,orth,structure)
            rows.append(dict(model=model,seed=p.seed,router=path.parent.name,windows=len(ds["test"]),
                             gauge_batch=min(len(ds["test"]),p.cfg.batch_size),stored_orth_error=orth,
                             rotated_descriptor_error=structure,**errors))
    write(DEST/"deployed_math.json",rows)
    print("actual float32 forecast paths",len(rows),"max gain identity error",max(v["gated_identity"] for v in rows))

if __name__=="__main__":
    torch.set_num_threads(2)
    with threadpool_limits(limits=1):
        main()
