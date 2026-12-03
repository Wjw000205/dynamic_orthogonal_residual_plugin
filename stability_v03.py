"""Common-origin comparisons. Zero rank is counted separately from active-head stability."""
import itertools
import json
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from torch.utils.data import DataLoader
from threadpoolctl import threadpool_limits
from analysis_v02 import routing,subspace
from development_v03 import CORE,OUT
from study_v02 import MODELS,SEEDS,load_data,DEVICE
from plugin import Plugin,context
from time_protocol import make_origin_blocks
from native import write


@torch.no_grad()
def main():
    records=[];cases=[];checks=[];time_rows=[]
    for model in MODELS:
        _,meta,ds=load_data(model);test=ds["test"];spl=meta["splits"]["test"]
        blocks=make_origin_blocks(test.origins,spl["start"],spl["stop"],96,96)
        families=[p.name for p in (OUT/"real"/model/"2027").iterdir() if p.is_dir()]
        for family,method in itertools.product(families,(*CORE,"shuffled")):
            models=[];series=[];pick=[]
            for seed in SEEDS:
                root=OUT/"real"/model/str(seed)/family
                p=Plugin.load(root/(method+".pt"),expected=meta).to(DEVICE)
                models.append(p)
                losses=np.load(root/"paired_losses.npz")[method]
                order=np.argsort(losses[:,0]-losses[:,4],kind="stable")
                pick.append(order[[0,(len(order)-1)//2,-1]])
                series.append(dict(states=[],g=[],energy=[],curve=[],active=[],reference=[]))
            pos=0
            for x,b,y,o in DataLoader(test,batch_size=64):
                x,b=x.to(DEVICE),b.to(DEVICE);r=y.numpy()-b.cpu().numpy()
                for si,(p,store) in enumerate(zip(models,series)):
                    out=p(x,b)
                    jj=out["state_id"].cpu().numpy()
                    ctx=context(x,b,p.indices,p.cfg).cpu().numpy()
                    proto,ood,state,_=routing(p,ctx,o.numpy(),spl["start"],spl["stop"])
                    low=p.support.cpu().numpy()[proto]<p.cfg.min_support
                    if p.frame_policy=="global":state[:]=0
                    rank=p.mask.cpu().numpy()[state].sum(-1)
                    expected=np.where(ood,1,np.where(low,2,np.where(rank.sum(1)==0,3,0)))
                    if not (np.array_equal(state,jj) and np.array_equal(expected,out["fallback_reason"].cpu()) and np.array_equal(out["effective_ranks"].cpu(),rank*p.gate())):
                        raise AssertionError("routing discrepancy "+str(o.tolist()))
                    v=out["raw_components"].cpu().numpy()
                    gain=(2*r[:,None]*v-v*v).mean((2,3))
                    for k,val in [("states",jj),("active",rank>0),("g",gain),("energy",(v*v).mean((2,3))),("curve",v)]:
                        store[k].append(val)
                    for label,index in zip(("min","median","max"),pick[si]):
                        if pos<=index<pos+len(x):
                            i=index-pos;u=out["geometry_columns"][i]
                            cases.append(dict(model=model,seed=SEEDS[si],family=family,method=method,case=label,origin=int(o[i]),
                                target=meta["targets"][0],state=int(jj[i]),support=int(out["support"][i]),rank=rank[i].tolist(),
                                prediction=out["prediction"][i,:,0].tolist(),base=b[i,:,0].tolist(),truth=y[i,:,0].tolist(),
                                components=out["components"][i,:,:,0].tolist(),raw_components=v[i,:,:,0].tolist(),
                                active_coefficients=out["coefficients"][i,:,:,0].tolist(),coverage=u.square().sum(-1).tolist(),
                                offline_discovery_id=p.discovery,postlabel_raw_gain=gain[i].tolist()))
                pos+=len(x)
            for p,z,seed in zip(models,series,SEEDS):
                for field in ("states","active","g","energy","curve"):z[field]=np.concatenate(z[field])
                checks.append(dict(model=model,seed=seed,family=family,method=method,n=pos,reason_rank_state_mismatches=0))
                for j,ix in enumerate(blocks):
                    for k in range(3):
                        keep=ix[z["active"][ix,k]]
                        time_rows.append(dict(model=model,seed=seed,family=family,method=method,block=j,head=k,windows=len(ix),
                            raw_active=len(keep),actual_active=len(keep)*int(p.gate()),zero_rank=len(ix)-len(keep),
                            active_gain=float(z["g"][keep,k].mean()) if len(keep) else None,
                            active_energy=float(z["energy"][keep,k].mean()) if len(keep) else None))
            for i,j in itertools.combinations(range(3),2):
                a,b=series[i],series[j]
                u,v=models[i].q.cpu().numpy(),models[j].q.cpu().numpy()
                for sa,sb in set(zip(a["states"].tolist(),b["states"].tolist())):
                    ix=np.flatnonzero((a["states"]==sa)&(b["states"]==sb))
                    aa=np.flatnonzero(a["active"][ix[0]]);bb=np.flatnonzero(b["active"][ix[0]])
                    # Match only active groups. Cost uses physical projector and outputs on common origins.
                    cost=np.zeros((len(aa),len(bb)));diag={}
                    for ia,k in enumerate(aa):
                        for ib,l in enumerate(bb):
                            desc=subspace(u[sa,k],v[sb,l])
                            ca,cb=a["curve"][ix,k],b["curve"][ix,l]
                            rms=float(np.square(ca-cb).mean()**.5)
                            cost[ia,ib]=desc["projector_distance"]/max(1,sum(desc["ranks"]))**.5+rms/max(1e-8,float(np.square(ca).mean()+np.square(cb).mean())**.5)
                            diag[ia,ib]=dict(left=int(k),right=int(l),output_rmse=rms,
                                    gain_sign_agreement=float((np.sign(a["g"][ix,k])==np.sign(b["g"][ix,l])).mean()),**desc)
                    x,y=linear_sum_assignment(cost)
                    records.append(dict(model=model,family=family,method=method,seed_pair=[SEEDS[i],SEEDS[j]],
                        state_pair=[sa,sb],windows=len(ix),left_active=len(aa),right_active=len(bb),
                        jointly_zero_by_view=int((~a["active"][ix[0]]&~b["active"][ix[0]]).sum()),
                        one_zero_by_view=int((a["active"][ix[0]]!=b["active"][ix[0]]).sum()),
                        gates=[models[i].gate(),models[j].gate()],matched=[diag[k,l] for k,l in zip(x,y)],
                        fixed_view=[d for d in diag.values() if d["left"]==d["right"]]))
    write(OUT/"explanation.json",dict(active_cross_seed=records,time_blocks=time_rows,cases=cases))
    write(OUT/"p2_route_checks.json",checks)

if __name__=="__main__":
    torch.set_num_threads(2)
    with threadpool_limits(limits=1):main()
