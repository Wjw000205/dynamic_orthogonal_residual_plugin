"""Common-random-number mechanism experiments on legal, independent synthetic windows."""
from dataclasses import replace,asdict
from pathlib import Path
import time
import numpy as np
import pandas as pd
import torch
from torch.utils.data import TensorDataset
from sklearn.metrics import adjusted_rand_score,confusion_matrix
from threadpoolctl import threadpool_limits
from analysis_v02 import accumulate,routing,subspace
from experiment import DEVICE,fit,batches,install_geometry
from metrics_v02 import methods,measure
from settings import Config,fingerprint
from study_v02 import features,tensor_hash
from plugin import Plugin
from native import write


def generate(rank,seed,case):
    rng=np.random.default_rng(seed)
    h,l=16,96
    axes=np.cos((np.arange(h)+.5)[:,None]*np.arange(1,9)*np.pi/h)*np.sqrt(2/h)
    splits={}
    for split,n in zip(("fit","geom","select","test"),(1536,768,512,768)):
        prob=.03 if case=="sparse" and split!="test" else .5
        state=(rng.random(n)<prob).astype(int)
        z=rng.normal(size=(n,4))
        x=rng.normal(0,.08,(n,l,4))
        x[:,-4:,0]+=z[:,0,None]
        x[:,:6,0]+=z[:,1,None]
        x[:,:,1]+=z[:,2,None]
        x[:,:,2]+=z[:,3,None]
        b=np.broadcast_to((2*state-1)[:,None,None],(n,h,1)).copy()
        if case=="hidden":
            b[:]=0
        obs=np.stack([x[:,-4:,0].mean(1),x[:,:6,0].mean(1),x[:,:,1].mean(1),x[:,:,2].mean(1)],1)
        if case=="symmetric":
            cc=x[:,:,1:].mean(1)
            obs[:,2]=cc.mean(1)
            obs[:,3]=(cc**2).mean(1)-2/3
        if case=="single":
            x[:,-4:,0]=z
            obs=x[:,-4:,0].copy()
        ideal=np.zeros((n,3,h,1))
        oracle=np.zeros((n,h))
        unobserved_mean=np.zeros_like(oracle)
        for a in range(rank):
            static=case=="noise_only"
            future=axes[:,a] if static else axes[:,a+4*state].T
            pair=axes[:,a] if static else axes[:,a]+axes[:,a+4]
            oracle+=obs[:,a,None]*future
            unobserved_mean+=obs[:,a,None]*pair*(1 if static else .5)
            k=0 if case=="single" else (0,1,2,2)[a]
            ideal[:,k,:,0]+=obs[:,a,None]*pair
        noise=rng.normal(0,.15,(n,h))
        if case=="noise_only":
            noise+=rng.normal(size=(n,1))*axes[:,4+state].T
        y=b+(oracle+noise)[:,:,None]
        ds=TensorDataset(*(torch.from_numpy(v).float() for v in (x,b,y)),torch.arange(n))
        splits[split]=(ds,state,ideal.astype("float32"),oracle,unobserved_mean if case=="hidden" else oracle)
    return splits,axes


def run(rank,seed,case,view):
    cfg=Config(seed=seed,epochs=100,patience=10,cross_view=view)
    data,axes=generate(rank,seed,case)
    meta=dict(columns=["target","role2","role3","other"],target_indices=[0])
    torch.manual_seed(seed)
    p=Plugin(16,[0],meta,cfg=cfg).to(DEVICE)
    trace=[]
    start=time.perf_counter()
    fit(p.experts,data["fit"][0],data["select"][0],[0],cfg.seed,cfg,trace)
    p.eval()
    elapsed=time.perf_counter()-start
    ctx={s:features(d[0],cfg,[0]) for s,d in data.items()}
    p.fit_router(ctx["fit"])
    proposals={}
    with torch.no_grad():
        for s,d in data.items():
            proposals[s]=torch.cat([p.experts(x,b,[0]).cpu() for x,b,_,_ in batches(d[0],cfg=cfg)]).numpy()
    rows=[]
    upper={}
    for split,(ds,state,_,oracle,bayes) in data.items():
        residual=(ds.tensors[2]-ds.tensors[1]).numpy()[:,:,0]
        upper[split]=dict(latent_state_oracle=float(np.mean((residual-oracle)**2)),
                          observable_bayes=float(np.mean((residual-bayes)**2)))
    for candidate in (("ideal","learned") if view=="anonymous" else ("learned",)):
        for route in ("true","learned"):
            prepared={}
            for s,(ds,state,ideal,_,_) in data.items():
                _,b,y,_=ds.tensors
                m=ideal if candidate=="ideal" else proposals[s]
                if route=="true":
                    j,ood=state+1,np.zeros(len(state),bool)
                else:
                    j,ood,*_=routing(p,ctx[s].cpu().numpy(),np.arange(len(state)),0,len(state)+15)
                prepared[s]=dict(m=m,r=(y-b).numpy(),base=b.numpy(),target=y.numpy(),j=j,ood=ood,truth=state)
            g=prepared["geom"]
            moments=accumulate(g["r"],g["m"],g["j"],g["ood"],cfg)
            bank,ridge,dg=install_geometry(p,moments,cfg)
            support=np.array([m.n for m in moments])
            methods_here=methods(bank,ridge)
            for split in ("select","test"):
                a=prepared[split]
                a["used"]=np.where(a["ood"]|(support[a["j"]]<cfg.min_support),0,a["j"])
            test=prepared["test"]
            true=test["truth"]
            j=test["j"]
            cm=np.zeros((2,cfg.prototypes),int)
            np.add.at(cm,(true,j-1),1)
            scores={}
            for k,B in methods_here.items():
                result=measure(B,test["used"],test,cfg)
                sel=measure(B,prepared["select"]["used"],prepared["select"],cfg)
                sm=sel["rows"].mean(0)
                bm,_,mse,_=result["rows"].mean(0)
                scores[k]=dict(mse=mse,gated_mse=mse if sm[0]>sm[2] else bm,gate=bool(sm[0]>sm[2]))
            alignment=[]
            for state in np.unique(test["used"]):
                frame=bank["dynamic_orth"][int(state)].cpu().numpy()
                union=np.column_stack([q[:,q.any(0)] for q in frame])
                for t in range(2):
                    keep=(test["used"]==state)&(true==t)
                    if keep.any():
                        off=4*t if case!="noise_only" else 0
                        alignment.append(dict(route=int(state),truth=t,count=int(keep.sum()),
                                              **subspace(union,axes[:,off:off+rank])))
            for k,score in scores.items():
                rows.append(dict(case=case,true_rank=rank,seed=seed,view=view,candidate=candidate,router=route,method=k,
                    config_hash=cfg.digest,candidate_hash=tensor_hash(p.experts) if candidate=="learned" else fingerprint(["ideal",case,rank,seed]),
                    **score,gain_vs_global=scores["global_orth"]["mse"]-score["mse"],local_rate=float((test["used"]!=0).mean()),
                    low_support=float((support[j]<cfg.min_support).mean()),ood=float(test["ood"].mean()),
                    support=support.tolist(),purity=float(cm.max(0).sum()/len(true)),ari=float(adjusted_rand_score(true,j)),
                    confusion=cm.tolist(),alignment=alignment,ranks=p.mask.sum(-1).tolist(),upper=upper["test"],
                    status="OK",training_epochs=len(trace) if candidate=="learned" else 0,
                    hit_cap=len(trace)==cfg.epochs if candidate=="learned" else False))
    return rows,dict(trace=trace,seconds=elapsed,upper=upper,config=asdict(cfg))


def main():
    dest=Path("reports_v02/factorial")
    dest.mkdir(exist_ok=True)
    jobs=[(r,s,"core","anonymous") for r in (0,1,2,4) for s in (2027,2028,2029)]
    jobs += [(4,s,"core",v) for v in ("identity","matched_anonymous") for s in (2027,2028,2029)]
    jobs += [(4,2027,c,"anonymous") for c in ("hidden","noise_only","single","sparse","symmetric")]
    jobs += [(4,2027,"symmetric",v) for v in ("identity","matched_anonymous")]
    allrows=[]
    import json
    from study_v02 import source
    from native import sha
    code=source()
    for job in jobs:
        key=fingerprint([job,code["code_hash"],sha(Path(__file__))])
        path=dest/(key+".json")
        if not path.exists():
            rows,training=run(*job)
            write(path,dict(identity=key,job=job,rows=rows,training=training,code=code))
        allrows+=json.loads(path.read_text())["rows"]
        print(job,flush=True)
    write(dest.parent/"synthetic_factorial_results.json",allrows)
    pd.DataFrame(allrows).to_csv(dest.parent/"synthetic_factorial_results.csv",index=False)

if __name__=="__main__":
    torch.set_num_threads(2)
    with threadpool_limits(limits=1):
        main()
