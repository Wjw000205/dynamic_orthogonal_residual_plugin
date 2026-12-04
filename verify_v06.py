"""Zero-training structure admission. Emits measured errors, including negative controls."""
import copy
import tempfile
from pathlib import Path
import torch
import numpy as np
from adapt_v05 import read
from component_v06 import ComponentPlugin,ComponentSpec,balanced
from plugin import Plugin,stats
from mechanism_v03 import CFG,COLS
from factorial_v02 import generate
from native import write,sha

OUT=Path("reports_v06")
ERR={}


def close(name,a,b):
    torch.testing.assert_close(a,b,atol=3e-5,rtol=2e-5)
    ERR[name]=float((a-b).abs().max()) if a.numel() else None


def fixture(r=8,k=8,cap=6):
    p=ComponentPlugin(16,[0],dict(columns=COLS,target_indices=[0]),CFG(2027),ComponentSpec(k,r or 1,16),[r,max(0,r-3),0,r,0])
    for j,n in enumerate(p.ranks):
        p.union[j,:,:n]=torch.linalg.qr(torch.randn(16,n))[0]
        p.owner[j,:n]=torch.tensor(balanced(n,cap))
    with torch.no_grad(): p.predictor.readout[-1].weight.normal_(0,.1)
    p.mark_ready("implementation_fixture")
    p.eval().validate()
    return p


def coeff_loss(q,m,r):
    return (q.transpose(-1,-2)@(m-r[:,None])).square().sum()/r.numel()


def structure():
    torch.set_num_threads(1)
    torch.manual_seed(88)
    ctx=torch.randn(5,2,96)
    queries=torch.randn(5,16,2,4)
    states=torch.tensor([0,1,2,3,0])
    rr=torch.randn(5,16,2)
    plans={}
    for k,r,cap in [(1,8,1),(3,8,3),(5,8,5),(6,8,6),(8,8,8),(9,12,9),(65,8,3)]:
        p=fixture(r,k,cap)
        if k==65: p.owner[p.owner==2]=64
        slots,q,mask,m,a,v,_=p.compute(ctx,queries,states)
        assert mask[0].sum()==r and (mask[0].any(-1)).sum()==cap
        plans[str(k)]=dict(slots=k,occupied=slots.tolist(),ranks=mask[0].sum(-1).tolist(),batch_K=mask.any(-1).sum(-1).tolist())
        assert (mask.any(-1).sum(-1)<=mask.sum((1,2))).all()
        close(f"membership_{k}",q@(q.transpose(-1,-2)@v),v)
        gram=torch.einsum("nkhc,nlhc->nkl",v,v)
        close(f"cross_{k}",gram-torch.diag_embed(gram.diagonal(dim1=1,dim2=2)),torch.zeros_like(gram))
        close(f"reconstruction_{k}",q@a,v)
        U=p.union[states]
        close(f"union_{k}",(q@q.transpose(-1,-2)).sum(1),U@U.transpose(-1,-2))
        fixed=torch.randn(len(states),r,2)
        close(f"posthoc_{k}",(q@fixed[:,None]).sum(1),U@fixed)
    p=fixture()
    s=torch.zeros(5,dtype=torch.long)
    _,q,mask,m,a,v,_=p.compute(ctx,queries,s)
    risk=(rr-v.sum(1)).square().mean()
    loss=coeff_loss(q,m,rr)
    u=p.union[s]
    omission=(rr-u@(u.transpose(-1,-2)@rr)).square().mean()
    close("risk_identity",risk,loss+omission)
    params=[*p.predictor.parameters(),p.rotations[0]]
    gr=torch.autograd.grad(risk,params,retain_graph=True)
    gl=torch.autograd.grad(loss,params)
    for label,x,y in [("shared_gradient",gr[:-1],gl[:-1]),("rotation_gradient",gr[-1:],gl[-1:])]:
        close(label,torch.cat([t.flatten() for t in x]),torch.cat([t.flatten() for t in y]))
    assert gr[-1].norm()>1e-7
    swap=p.union[0].clone()
    theta=torch.tensor([[.8,-.6],[.6,.8]])
    p.union[0,:,:2]=swap[:,:2]@theta
    _,_,_,_,a2,v2,_=p.compute(ctx,queries,s)
    close("internal_frame",v2,v)
    close("covariant_coeff",a2[:,0,:2],theta.T@a[:,0,:2])
    p.union[0]=swap
    old=p.owner.clone()
    p.owner[0,:8]=5-old[0,:8]
    vp=p.compute(ctx,queries,s)[5]
    close("permutation",vp,v.flip(1))
    p.owner.copy_(old)
    order=torch.randperm(8)
    p.union[0]=swap[:,order]
    p.owner[0]=old[0,order]
    close("column_permutation",p.compute(ctx,queries,s)[5],v)
    p.union[0]=swap
    p.owner.copy_(old)
    p.union[0,:,[0,2]]=swap[:,[0,2]]@theta
    diff=(p.compute(ctx,queries,s)[5].sum(1)-v.sum(1)).abs().max().item()
    assert diff>1e-6
    p.owner[0].zero_()
    one=p.compute(ctx,queries,s)[5]
    p.union[0]=swap
    close("single_rotation",p.compute(ctx,queries,s)[5],one)
    regroup=(one.sum(1)-v.sum(1)).abs().max().item()
    assert regroup>1e-6
    return dict(plans=plans,cross_rotation_change=diff,partition_change=regroup,rotation_grad_norm=float(gr[-1].norm()))


def admission():
    results=structure()
    p=fixture()
    x=torch.randn(12,96,4);b=torch.randn(12,16,1)
    p.nproto.fill_(1);p.support.fill_(100)
    for case in ("ood","low","empty","off"):
        model=copy.deepcopy(p)
        model.cutoff.fill_(-1 if case=="ood" else 1e6)
        if case=="low": model.support[1]=0
        if case=="empty": model=fixture(0)
        model.select([1],[1 if case=="off" else 0],[0])
        with tempfile.TemporaryDirectory() as td:
            path=Path(td)/"fixture.pt"
            model.save(path)
            model=ComponentPlugin.load(path)
        o=model(x,b);snap=model.prepare_inference()
        close(case+"_sum",o["prediction"],b+o["components"].sum(1))
        close(case+"_fast",model(x,b,return_aux=False),snap(x,b,return_aux=False))
        image=snap(x,b)
        for key,val in o.items():
            other=image[key]
            if torch.is_tensor(val):
                if val.is_floating_point(): close(case+"_"+key,val,other)
                else: assert torch.equal(val,other)
            else: assert val==other
        if case in ("ood","low"): assert (o["state_id"]==0).all() and (o["fallback_reason"]==(1 if case=="ood" else 2)).all()
        if case=="empty": assert not o["raw_R"].any()
        if case=="off": assert not o["executed_K"].any() and o["raw_components"].any()
        if case=="ood":
            for edit in ("rotation","plan","network","schema"):
                mod=copy.deepcopy(model)
                with torch.no_grad():
                    if edit=="rotation": mod.rotations[0][0,1]+=.1
                    elif edit=="plan": mod.owner[0,0]=7
                    elif edit=="network": mod.predictor.readout[-1].weight.add_(.1)
                    else: mod.meta["scale"]="changed"
                try: mod.prepare_inference()
                except ValueError: pass
                else: raise AssertionError("stale snapshot allowed")
    # Recheck the published development evidence and old loader.
    prior=read(Path("reports_v05/results.json"))
    replay=[]
    for seed in (2027,2028,2029):
        path=Path(f"reports_v05/runs/{seed}/dct/SPACE_MATCHED.pt")
        orig=Plugin.load(path)
        ds=generate(4,seed,"core")[0]["test"][0]
        xs,bs,ys,_=ds.tensors
        with torch.no_grad(): pred=torch.cat([orig(xx,bb,return_aux=False) for xx,bb in zip(xs.split(64),bs.split(64))])
        mse=float((pred.double()-ys.double()).square().mean())
        old=next(v for v in prior if v["seed"]==seed and v["decoder"]=="dct" and v["group"]=="SPACE_MATCHED")
        assert abs(mse-old["raw_mse"])<5e-6
        replay.append(dict(seed=seed,mse=mse,archived=old["raw_mse"],sha=sha(path)))
    orig=Plugin.load(Path("reports_v05/runs/2027/dct/SPACE_MATCHED.pt"))
    m=ComponentPlugin.from_legacy(orig,6)
    x=torch.zeros(2,96,4)
    u=torch.zeros(96);u[:3]=torch.tensor([1.,-2.,1.])
    x[0,:,1]=u;x[1,:,1]=u.flip(0)
    b=torch.zeros(2,16,1)
    ctx,query,state,*_=m.encode(x,b)
    close("collision_stats",stats(x)[0],stats(x)[1])
    close("collision_encoder",ctx[0],ctx[1])
    close("collision_query",query[0],query[1])
    assert state[0]==state[1]
    coeff=x[:,-1,1]-x[:,0,1]
    axis=m.union[state[0],:,0]
    target=coeff[:,None]*axis
    close("collision_target",target@axis,coeff)
    # This grid has an exactly representable affine slope. Identical single-sample
    # GEMM shapes also avoid small batch-lane rounding differences.
    x65=torch.zeros(2,65,4)
    x65[0,:3,1]=torch.tensor([1.,-2.,1.])
    x65[1,:,1]=x65[0,:,1].flip(0)
    ca,qa,sa,*_=m.encode(x65[:1],b[:1])
    cb,qb,sb,*_=m.encode(x65[1:],b[1:])
    assert torch.equal(stats(x65[:1]),stats(x65[1:])) and torch.equal(ca,cb)
    assert torch.equal(qa,qb) and torch.equal(sa,sb)
    axis65=m.union[sa[0],:,0]
    exact_coeff=x65[:,-1,1]-x65[:,0,1]
    close("collision_exact_input_coeff",(exact_coeff[:,None]*axis65)@axis65,exact_coeff)
    write(OUT/"collision.json",dict(exact_fixture=dict(history_length=65,bit_equal_stats=True,
            bit_equal_encoder=True,bit_equal_query=True,state=int(sa),coefficients=exact_coeff.tolist()),history_stat=stats(x)[:,1].tolist(),state=state.tolist(),
          coefficient=coeff.tolist(),projected_target_coeff=(target@axis).tolist(),encoder_max_error=ERR["collision_encoder"]))
    write(OUT/"structural_checks.json",dict(status="OK",**results,errors=ERR,legacy_replay=replay))


if __name__=="__main__":
    admission()
