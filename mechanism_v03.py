"""Paired synthetic bottleneck, coefficient-budget, decoder and conditional-action experiments."""
import argparse
import copy
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from threadpoolctl import threadpool_limits
from factorial_v02 import generate
from experiment import DEVICE,fit,batches,count,sync_time
from settings import Config,fingerprint
from analysis_v02 import accumulate,local_frame,routing,subspace
from plugin import Plugin,context,query
from study_v02 import features,tensor_hash
from native import sha,write

OUT=Path("reports_v03")
HEAD=[0,1,2,2]
CFG=lambda seed:Config(seed=seed,epochs=100,patience=10,cross_view="identity")
COLS=["target","role2","role3","other"]


def predict(net,ds):
    with torch.no_grad():
        return torch.cat([net(x,b,[0]).cpu() for x,b,_,_ in batches(ds,cfg=net.cfg)]).numpy()[:,:,:,0]


def true_bank(axes,rank,assign=None,static=False):
    bank=[]
    for j in range(2):
        directions=axes[:,(0 if static else 4*j):][:,:rank]
        labels=np.array(HEAD[:rank] if assign is None else assign[j],dtype=int)
        bank.append([directions[:,labels==k] for k in range(3)])
    return bank


def apply_frames(bank,ids,m):
    delta=np.zeros_like(m,dtype="float64")
    for j in np.unique(ids):
        sel=ids==j
        for k,q in enumerate(bank[j]):
            delta[sel,k]=(m[sel,k]@q)@q.T
    return delta


def summarize_prediction(bank,ids,proposals,ds,mu,states,truth,noise_variance=.0225):
    y=(ds.tensors[2]-ds.tensors[1]).numpy()[:,:,0]
    delta=apply_frames(bank,ids,proposals)
    signal=np.asarray(mu,dtype=float)
    signal_projection=apply_frames(bank,ids,np.repeat(signal[:,None],3,axis=1))
    omit=((signal-signal_projection.sum(1))**2).mean()
    coef=np.square(signal_projection-delta).mean((0,2))
    pred=delta.sum(1)
    mse=np.square(y-pred).mean()
    signal_mse=np.square(signal-pred).mean()
    assert abs(signal_mse-omit-coef.sum())<1e-6
    errors=[];union_errors=[];outside=[];outside_branch=[];dist=[]
    for j in range(2):
        sel=states==j
        u=np.column_stack(truth[j])
        err=[];un=[];out=[];ob=[]
        for k,q in enumerate(truth[j]):
            m=proposals[sel,k].astype(float)
            err.append(float(np.square((m-signal[sel])@q).sum()/sel.sum()/y.shape[1]))
            un.append(float(np.square((m@u)@u.T-signal[sel]).mean()))
            out.append(float(np.square(m-(m@u)@u.T).mean()))
            ob.append(float(np.square(m-(m@q)@q.T).mean()))
        errors.append(err);union_errors.append(un);outside.append(out);outside_branch.append(ob)
        for route in np.unique(ids[sel]):
            dist.append(dict(state=j,route=int(route),n=int((sel&(ids==route)).sum()),union=subspace(np.column_stack(bank[route]),u),
                             branches=[subspace(q,v) for q,v in zip(bank[route],truth[j])]))
    return dict(mse=float(mse),base_mse=float((y*y).mean()),gain=float((y*y).mean()-mse),signal_error=float(signal_mse),
                irreducible=float(noise_variance),space_omission=float(omit),coefficient_error=float(coef.sum()),
                per_head_coefficient_error=coef.tolist(),conditional_risk=float(noise_variance+omit+coef.sum()),
                observed_noise=float(np.square(y-signal).mean()),finite_sample_cross=float(mse-np.square(y-signal).mean()-signal_mse),
                true_head_coefficient_errors=errors,head_true_union_errors=union_errors,outside_true_union_energy=outside,
                outside_structural_head_energy=outside_branch,alignment=dist)


def materialize(seed):
    cfg=CFG(seed); data,axes=generate(4,seed,"core")
    torch.manual_seed(seed)
    p=Plugin(16,[0],dict(columns=COLS),cfg=cfg).to(DEVICE)
    dest=OUT/"synthetic"/str(seed);dest.mkdir(parents=True,exist_ok=True)
    cp=dest/"original_identity.pt"
    trace=[]
    if cp.exists():
        rec=torch.load(cp,weights_only=True,map_location=DEVICE)
        p.experts.load_state_dict(rec["weights"]);trace=rec["trace"];seconds=rec["seconds"]
    else:
        t=time.perf_counter()
        fit(p.experts,data["fit"][0],data["select"][0],[0],seed,cfg,trace)
        seconds=time.perf_counter()-t
        torch.save(dict(weights=p.experts.state_dict(),trace=trace,seconds=seconds,seed=seed),cp)
    p.eval()
    contexts={s:features(d[0],cfg,[0]) for s,d in data.items()}
    p.fit_router(contexts["fit"])
    prop={s:predict(p.experts,d[0]) for s,d in data.items()}
    expected=pd.read_csv("reports_v02/synthetic_factorial_results.csv")
    old=expected[(expected.seed==seed)&(expected["case"]=="core")&(expected.view=="identity")&(expected.candidate=="learned")]
    old_hash=str(old.candidate_hash.iloc[0])
    old_trace=next(json.loads(f.read_text())["training"]["trace"] for f in Path("reports_v02/factorial").glob("*.json")
                   if json.loads(f.read_text())["job"]==[4,seed,"core","identity"])
    trace_delta=max(abs(a["validation"]-b["validation"]) for a,b in zip(trace,old_trace))
    routes={s:routing(p,ctx.cpu().numpy(),np.arange(len(ctx)),0,len(ctx)+15)[:2] for s,ctx in contexts.items()}
    gj,ood=routes["geom"]
    dg,sg,ig,_,_=data["geom"]
    residual=(dg.tensors[2]-dg.tensors[1]).numpy()
    out=[]
    for label,j,bad in [("A_learned_router",gj,ood),("B_true_state",sg+1,np.zeros(len(sg),bool))]:
        moms=accumulate(residual,prop["geom"][:,:,:,None],j,bad,cfg)
        frames=local_frame(moms,cfg)
        support=np.array([m.n for m in moms])
        test,states,ideal,latent,mu=data["test"]
        tj,tood=routes["test"] if label.startswith("A") else (states+1,np.zeros(len(states),bool))
        ids=np.where(tood|(support[tj]<cfg.min_support),0,tj)
        scores=summarize_prediction(frames,ids,prop["test"],test,mu,states,true_bank(axes,4))
        ref=old[(old.router==("learned" if label.startswith("A") else "true"))&(old.method=="dynamic_orth")].iloc[0]
        assert abs(ref.mse-scores["mse"])<5e-6
        out.append(dict(method=label,old_mse=float(ref.mse),**scores))
        if label.startswith("A"): learned_frames,learned_support=frames,support
    assignment=[]
    for j in range(2):
        keep=sg==j
        q=axes[:,4*j:4*j+4]
        m=prop["geom"][keep]@q
        r=residual[keep,:,0]@q
        est=(2*r[:,None]*m-m*m).mean(0)/16
        assignment.append(est.argmax(0).tolist())
    for name,m,assignment_ in [("C_struct",prop["test"],None),("C_matched",prop["test"],assignment),("D_ideal_struct",ideal[:,:,:,0],None)]:
        info=summarize_prediction(true_bank(axes,4,assignment_),states,m,test,mu,states,true_bank(axes,4))
        out.append(dict(method=name,assignment=assignment_ or [HEAD,HEAD],**info))
    training=dict(old_candidate_hash=old_hash,bit_exact=tensor_hash(p.experts)==old_hash,validation_trace_max_delta=trace_delta,seed=seed,loss=trace,seconds=seconds,candidate_hash=tensor_hash(p.experts),checkpoint_sha=sha(cp))
    return p,data,axes,out,learned_frames,learned_support,training


def tensors(ds):
    x,b,y,_=ds.tensors
    obs=torch.stack([x[:,-4:,0].mean(1),x[:,:6,0].mean(1),x[:,:,1].mean(1),x[:,:,2].mean(1),b[:,0,0]],1)
    return obs.to(DEVICE),(y-b)[:,:,0].to(DEVICE)


def optimize(module,train,stop,forward,seed,epochs=100,patience=10,checkpoint=None):
    """Same labels, minibatch schedule and stop policy across paired coefficient heads."""
    rng=torch.Generator().manual_seed(seed)
    opt=torch.optim.AdamW([p for p in module.parameters() if p.requires_grad],lr=.001,weight_decay=.0001)
    trace=[];best=np.inf;wait=0;best_state=None
    torch.manual_seed(seed)
    start=time.perf_counter()
    for ep in range(epochs):
        module.train()
        total=0.
        for ids in torch.randperm(len(train[-1]),generator=rng).split(64):
            batch=[a[ids] for a in train]
            loss=(forward(module,batch[:-1])-batch[-1]).square().mean()
            opt.zero_grad();loss.backward();opt.step()
            total+=float(loss.detach())*len(ids)
        module.eval()
        with torch.no_grad():
            val=sum(float((forward(module,[a[i:i+64] for a in stop[:-1]])-stop[-1][i:i+64]).square().mean())*
                    len(stop[-1][i:i+64]) for i in range(0,len(stop[-1]),64))/len(stop[-1])
        trace.append(dict(epoch=ep+1,train=total/len(train[-1]),validation=val))
        if val<best:
            best_state=copy.deepcopy(module.state_dict());best=val;wait=0
        else:
            wait+=1
            if wait>=patience:break
    module.load_state_dict(best_state);module.eval()
    if checkpoint is not None:torch.save(best_state,checkpoint)
    return trace,time.perf_counter()-start


class Coefficients(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder=nn.Sequential(nn.Linear(5,32),nn.GELU(),nn.Linear(32,32))
        self.head=nn.Sequential(nn.Linear(32+16,32),nn.GELU(),nn.Linear(32,1))

    def forward(self,x,basis):
        z=self.encoder(x)[:,None].expand(-1,basis.shape[2],-1)
        a=self.head(torch.cat([z,basis.transpose(1,2)],2))
        return (basis@a)[:,:,0]


def coefficient_study(seed,data,axes):
    result=[]
    for method in ("fixed4","union8","dynamic4"):
        torch.manual_seed(seed+101)
        model=Coefficients().to(DEVICE)
        D=torch.tensor(axes,dtype=torch.float32,device=DEVICE)
        def prepare(ds):
            obs,y=tensors(ds)
            if method=="fixed4":basis=((D[:,:4]+D[:,4:])/2**.5).expand(len(y),-1,-1)
            elif method=="union8":basis=D.expand(len(y),-1,-1)
            else:basis=torch.stack([D[:,:4],D[:,4:]])[(obs[:,-1]>0).long()]
            return obs,basis,y
        tr,sel,te=[prepare(data[s][0]) for s in ("fit","select","test")]
        trace,seconds=optimize(model,tr,sel,lambda m,a:m(*a),seed,checkpoint=OUT/"synthetic"/str(seed)/(method+".pt"))
        with torch.no_grad():
            pred=model(*te[:2])
            mse=float((pred-te[2]).square().mean())
            signal=float((pred-torch.tensor(data["test"][4],device=DEVICE)).square().mean())
            sec=sync_time(lambda:model(te[0][:64],te[1][:64]))
        r=te[1].shape[2];stored=4 if method=="fixed4" else 8
        result.append(dict(method=method,mse=mse,signal_error=signal,active_rank=r,union_rank=stored,directions=stored,
            basis_bytes=16*stored*4,params=count(model),mac_based_flops=2*(5*32+32*32+r*(48*32+32+16)),
            latency_batch64_ms=sec*1000,seconds=seconds,trace=trace,fit_n=1536,stop_n=512))
    return result


@torch.no_grad()
def encoded(p,ds,idx):
    chunks=[]
    for x,b,y,_ in batches(ds,cfg=p.cfg):
        v=p.experts.encode_views(x,idx,(0,1,2))
        parts=[v[k] for k in range(3)]+[query(x,b,idx),(y-b)[:,None]]
        chunks.append([t.detach().cpu() for t in parts])
    return [torch.cat(v,0).to(DEVICE) for v in zip(*chunks)]


def head_experiment(p,ds,seed,kind,epochs,savepath=None):
    net=copy.deepcopy(p.experts).cpu()
    dim=p.h if p.h==16 else min(64,p.h)
    net.reset_heads(p.h,kind,dim,seed+3100)
    # Corresponding hidden maps have exactly the same starting parameters.
    reference=copy.deepcopy(p.experts).cpu()
    reference.reset_heads(p.h,"scalar",dim,seed+3100)
    for a,b in zip(net.heads,reference.heads):a[0].load_state_dict(b[0].state_dict())
    net.requires_grad_(False);net.heads.requires_grad_(True);net=net.to(DEVICE)
    def decode(m,fields):return m.decode(dict(enumerate(fields[:3])),fields[3],(0,1,2))
    trace,seconds=optimize(net,ds["fit"],ds["select"],decode,seed+8100,epochs=epochs,patience=p.cfg.patience,checkpoint=savepath)
    predictions={}
    with torch.no_grad():
        for s,d in ds.items():
            predictions[s]=torch.cat([decode(net,[t[i:i+64] for t in d[:-1]]).cpu() for i in range(0,len(d[-1]),64)])
    return net,trace,seconds,predictions


def router_study(seed,p,bank,support):
    def stage(offset,split):
        ds,truth,_,latent,mu=generate(4,seed+offset,"core")[0][split]
        m=predict(p.experts,ds)
        ctx=features(ds,p.cfg,[0]).cpu().numpy()
        j,bad,*_=routing(p,ctx,np.arange(len(ctx)),0,len(ctx)+15)
        y=(ds.tensors[2]-ds.tensors[1]).numpy()[:,:,0]
        gains=[];conditional=[]
        for frame in [None,*bank]:
            d=np.zeros_like(y) if frame is None else apply_frames([frame],np.zeros(len(y),int),m).sum(1)
            gains.append((2*y*d-d*d).mean(1));conditional.append((2*mu*d-d*d).mean(1))
        valid=np.ones((len(y),len(bank)+1),bool)
        valid[:,2:]=(~bad[:,None])&(support[1:]>=p.cfg.min_support)
        return dict(z=(ctx-p.mean.cpu().numpy())/p.std.cpu().numpy(),j=j,bad=bad,truth=truth,
                    g=np.stack(gains,1),star=np.stack(conditional,1),valid=valid,base=(y*y).mean(1))
    fit_,stop,confirm,test=[stage(i*10000,s) for i,s in enumerate(("fit","select","select","test"),1)]
    def fallback(g,valid):return np.where(valid,g,g[:,1:2])
    from gain_actions import fit_action_scores
    tr=fit_
    fit_start=time.perf_counter()
    beta,avg,table=fit_action_scores(tr["z"],tr["g"],tr["valid"],tr["j"])
    joint_fit_seconds=time.perf_counter()-fit_start
    reports=[]
    for method in ("KMeans","constant","prototype_table","linear_gain"):
        def choose(d):
            n=len(d["j"]);row=np.arange(n)
            pred=None
            if method=="KMeans":act=d["j"]+1
            elif method=="constant":
                pred=np.broadcast_to(avg,d["g"].shape);act=pred.argmax(1)
            elif method=="prototype_table":
                pred=table[d["j"]];act=pred.argmax(1)
            else:
                pred=np.column_stack([np.ones(n),d["z"]])@np.stack(beta).T
                act=np.where(d["valid"],pred,-np.inf).argmax(1)
            act=np.where(d["valid"][row,act],act,1)
            return act,pred
        def risk(d,use=True,gate=True):
            act,pred=choose(d);row=np.arange(len(act))
            if not use:act[:]=1
            if not gate:act[:]=0
            return float(d["g"][row,act].mean()),act,pred
        score,_,_=risk(stop);use=score>float(stop["g"][:,1].mean())
        cal,_,_=risk(confirm,use);gate=cal>0
        g,act,pred=risk(test,use,gate);raw,rawact,_=risk(test)
        best=np.where(test["valid"],test["star"],-np.inf).max(1)
        row=np.arange(len(act))
        regret=lambda a:float((best-test["star"][row,a]).mean())
        reports.append(dict(method=method,raw_gain=raw,gain=g,mse=float(test["base"].mean()-g),raw_regret=regret(rawact),
                  regret=regret(act),actions=np.bincount(act,minlength=len(bank)+1).tolist(),
                  raw_actions=np.bincount(rawact,minlength=len(bank)+1).tolist(),r_stop_keep=bool(use),confirm_on=bool(gate),
                  ood_rate=float(test["bad"].mean()),low_support=float((support[test["j"]]<p.cfg.min_support).mean()),
                  conditional_prediction_mse=float(((pred-test["star"])[test["valid"]]**2).mean()) if pred is not None else None,
                  budget=[len(d["j"]) for d in (fit_,stop,confirm,test)],bank_support=support.tolist()))
    from gain_actions import FrozenActionRouter
    frozen=copy.deepcopy(p)
    frozen.q.zero_();frozen.mask.zero_()
    for j,frame in enumerate(bank):
        for k,u in enumerate(frame):
            frozen.q[j,k,:,:u.shape[1]]=torch.from_numpy(u)
            frozen.mask[j,k,:u.shape[1]]=True
    frozen.support.copy_(torch.tensor(support))
    frozen.mark_ready(fingerprint(["synthetic/core",seed,"G_discover",tensor_hash(p.experts)]))
    dest=OUT/"synthetic"/str(seed)
    frozen.save(dest/"risk_bank.pt")
    ds=generate(4,seed+40000,"core")[0]["test"][0]
    for row in reports:
        module=FrozenActionRouter(frozen,beta,avg,table,row["method"],row["r_stop_keep"],row["confirm_on"]).to(DEVICE)
        actions=[];raw=[];actual=[]
        with torch.no_grad():
            for x,b,y,_ in batches(ds,cfg=p.cfg):
                out=module(x,b)
                actions.extend(out["action"].tolist());raw.extend(out["raw_action"].tolist())
                actual.extend((out["prediction"]-y).double().square().mean((1,2)).tolist())
        assert abs(np.mean(actual)-row["mse"])<5e-6
        np.testing.assert_array_equal(np.bincount(actions,minlength=len(bank)+1),row["actions"])
        np.testing.assert_array_equal(np.bincount(raw,minlength=len(bank)+1),row["raw_actions"])
        if row["method"]=="linear_gain":
            z=np.column_stack([np.ones(len(test["z"])),test["z"]])
            scores=z@beta.T
            err=np.where(test["valid"],abs(scores-test["star"]),0).max(1)
            gap=np.where(test["valid"],test["star"],-np.inf).max(1)-test["star"][np.arange(len(raw)),raw]
            assert np.all(gap<=2*err+1e-8)
            row["mean_epsilon"]=float(err.mean())
            row["max_regret_minus_bound"]=float((gap-2*err).max())
    policy_record=dict(beta=beta.tolist(),average=avg.tolist(),lookup=table.tolist(),policies=reports,
        joint_action_estimation_seconds=joint_fit_seconds,bank_hash=sha(dest/"risk_bank.pt"),R_fit_seed=seed+10000,R_stop_seed=seed+20000,G_confirm_seed=seed+30000,final_seed=seed+40000)
    policy_record["policy_id"]=fingerprint(policy_record)
    write(dest/"gain_actions.json",policy_record)
    return reports


def main():
    rows=[];training={};orig={}
    # A and B complete across all seeds before opening the paired decoder comparison.
    for seed in (2027,2028,2029):
        p,data,axes,A,bank,support,train=materialize(seed)
        orig[seed]=(p,data,axes,bank,support)
        for item in A:rows.append(dict(seed=seed,stage="A",**item))
        training[seed]=train
        print(seed,"A done",flush=True)
    for seed,(p,data,axes,bank,support) in orig.items():
        for entry in coefficient_study(seed,data,axes):rows.append(dict(seed=seed,stage="B",**entry))
        print(seed,"B done",flush=True)
    matched=[r for r in rows if r.get("method")=="C_matched"]
    candidate_trigger=all(r["signal_error"]>.0225 and np.min(r["head_true_union_errors"])>.0225 for r in matched)
    paired=[]
    for seed,(p,data,axes,bank,support) in orig.items():
        if candidate_trigger:
            encoded_data={s:encoded(p,d[0],[0]) for s,d in data.items()}
            for epochs in (100,400):
                runs=[]
                for kind in ("scalar","dct"):
                    dest=OUT/"synthetic"/str(seed)/f"{kind}_{epochs}.pt"
                    net,trace,seconds,pred=head_experiment(p,encoded_data,seed,kind,epochs,dest)
                    delta=pred["test"].numpy()[:,:,:,0]-data["test"][4][:,None]
                    loss=np.square(delta).mean((0,2))
                    row=dict(seed=seed,stage="C",method=kind,epochs_limit=epochs,epochs=len(trace),trace=trace,seconds=seconds,
                             signal_error=float(loss.mean()),per_head=loss.tolist(),params=count(net.heads),encoder_hash=training[seed]["candidate_hash"])
                    rows.append(row);runs.append(row)
                if epochs==400 or not all(len(r["trace"])==100 and np.argmin([t["validation"] for t in r["trace"][-10:]])>=5 for r in runs):
                    paired.append(runs[1]["signal_error"]<runs[0]["signal_error"]);break
        for item in router_study(seed,p,bank,support):rows.append(dict(seed=seed,stage="D",**item))
        print(seed,"C/D done",flush=True)
    for rank,case in [(0,"core"),(1,"core"),(4,"hidden"),(4,"noise_only")]:
        data,axes=generate(rank,2027,case)
        ds,j,ideal,latent,mu=data["test"]
        bank=true_bank(axes,rank,static=case=="noise_only")
        pred=apply_frames(bank,j,ideal[:,:,:,0]).sum(1)
        y=(ds.tensors[2]-ds.tensors[1]).numpy()[:,:,0]
        assert np.max(abs(pred-latent))<2e-6
        rows.append(dict(seed=2027,stage="oracle_regression",method=case,rank=rank,latent_oracle_mse=float(((y-latent)**2).mean()),
                         observable_bayes_mse=float(((y-mu)**2).mean()),oracle_uses_state=True,active_rank=rank))
    decision=dict(candidate_trigger=candidate_trigger,decoder_real_extension=bool(len(paired)==3 and all(paired)),
                  paired_direction=paired,real_gain_router="BLOCKED_INSUFFICIENT_CALIBRATION")
    write(OUT/"mechanism_results.json",rows);pd.DataFrame(rows).to_csv(OUT/"mechanism_results.csv",index=False)
    write(OUT/"mechanism_training.json",training);write(OUT/"expansion_decision.json",decision)
    print(decision,flush=True)

if __name__=="__main__":
    torch.set_num_threads(2)
    with threadpool_limits(limits=1):main()
