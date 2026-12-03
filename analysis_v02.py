"""Router audits, complete-target blocks and empirical geometry sensitivity."""
from dataclasses import asdict
import numpy as np
import torch
from experiment import estimate
from geometry import Moments,solve
from time_protocol import make_origin_blocks,make_geometry_holdout

FEATURES=[prefix+name for prefix in ("channel_mean_","channel_std_") for name in
          ("hist_mean","hist_std","hist_slope","hist_diff_rms","hist_lag1","forecast_mean_minus_last",
           "forecast_std","forecast_slope","forecast_diff_rms","short_long_std_ratio")]


def partition(origins,start,stop,h,length):
    block=(origins-start)//length
    inside=(origins+h<=start+(block+1)*length)&(start+(block+1)*length<=stop)
    return block,inside


def routing(p,features,origins,start,stop,enabled=True):
    cfg=p.cfg
    z=(features-p.mean.cpu().numpy())/p.std.cpu().numpy()
    centers=p.centers[:int(p.nproto)].cpu().numpy()
    sq=(z[:,None]-centers)**2
    nearest=sq.sum(-1).argmin(1)
    terms=sq[np.arange(len(z)),nearest]
    dist=terms.sum(1)**.5
    proto=nearest+1
    ood=dist>float(p.cutoff)
    support=p.support.cpu().numpy()
    low=support[proto]<cfg.min_support
    used=np.where(ood|low,0,proto)
    zero=~p.mask.cpu().numpy()[used].any((1,2))
    b,inside=partition(origins,start,stop,p.h,cfg.block_size(p.h))
    def counts(ids,valid):
        return np.bincount(ids[valid],minlength=cfg.prototypes+1)[1:].tolist()
    states=[]
    for j in range(1,cfg.prototypes+1):
        row={}
        for label,flag in [('before',proto==j),('after',(proto==j)&~ood)]:
            o=origins[flag]
            row[label]=dict(count=len(o),origin_range=[int(o.min()),int(o.max())] if len(o) else None,
                            full_target_blocks=len(set(b[flag&inside].tolist())),origin_blocks=len(set(b[flag].tolist())))
        states.append(row)
    def dist_stats(v):
        return dict(mean=float(v.mean()),std=float(v.std()),quantiles=np.quantile(v,[0,.25,.5,.75,.95,.99,1]).tolist())
    reason=np.where(ood,1,np.where(low,2,np.where(zero,3,0)))
    report=dict(features={n:dict(**dist_stats(features[:,i]),mean_z=float(z[:,i].mean()),
                     std_z=float(z[:,i].std()),distance_squared_mean=float(terms[:,i].mean()),
                     ood_squared_mean=float(terms[ood,i].mean()) if ood.any() else None)
                     for i,n in enumerate(FEATURES)},distance=dist_stats(dist),cutoff=float(p.cutoff),
               before=counts(proto,np.ones(len(z),bool)),after_ood=counts(proto,~ood),state=states,
               trigger_ood=float(ood.mean()),trigger_low_support=float(low.mean()),trigger_zero_rank=float(zero.mean()),
               reason_counts=np.bincount(reason,minlength=4).tolist(),eligible_local=float((~low).mean()),
               routed_local=float((used!=0).mean()),global_correction=float(((used==0)&~zero&enabled).mean()),
               local_correction=float(((used!=0)&~zero&enabled).mean()),zero_correction=float((zero|~np.full(len(z),enabled)).mean()))
    return proto,ood,used,report


def accumulate(r,m,proto,ood,cfg,indices=None):
    h=r.shape[1]
    moments=[Moments(h,cfg=cfg) for _ in range(cfg.prototypes+1)]
    indices=np.arange(len(r)) if indices is None else indices
    for i in range(0,len(indices),cfg.batch_size):
        ix=indices[i:i+cfg.batch_size]
        rr,mm=r[ix],m[ix]
        moments[0].add(rr,mm)
        for j in range(1,len(moments)):
            keep=(proto[ix]==j)
            if cfg.filter_geometry_ood:
                keep &= ~ood[ix]
            moments[j].add(rr[keep],mm[keep])
    return moments


def pooled_moments(blocks,weights,cfg):
    joined=[Moments(b.h,cfg=cfg) for b in blocks[0]]
    for rep,block in zip(weights,blocks):
        if rep:
            for out,m in zip(joined,block):
                for key in ("n","energy","ops","rhs","gram","pca","outside"):
                    setattr(out,key,getattr(out,key)+int(rep)*getattr(m,key))
    return joined


def local_frame(moments,cfg,eps=None):
    total=moments[0]
    tau=cfg.penalty*max(total.energy/total.n,1e-12)
    frames=[]
    for j,local in enumerate(moments):
        if j and local.n<cfg.min_support:
            frames.append(frames[0])
            continue
        op,_=estimate(local,total,cfg)
        q,_=solve(op,tau+(eps[j] if eps is not None else 0.),cfg=cfg)
        frames.append([local.D@u for u in q])
    return frames


def frame_score(frames,r,m,state):
    v=np.zeros_like(r,dtype=np.float64)
    for j in np.unique(state):
        sel=state==j
        for k,u in enumerate(frames[j]):
            v[sel]+=u@(u.T@m[sel,k])
    return float(np.mean(2*r*v-v*v))


def block_diagnostic(r,m,proto,ood,origins,start,stop,cfg):
    h=r.shape[1]
    groups=make_origin_blocks(origins,start,stop,h,cfg.block_size(h))
    folds=list(make_geometry_holdout(origins,start,stop,h,cfg.block_size(h)))
    supported=[accumulate(r,m,proto,ood,cfg,g) for g in groups]
    n=len(groups)
    info=dict(block_length=cfg.block_size(h),start=start,stop=stop,complete_blocks=n,
              origin_blocks=n,semantics="origin blocks; partial tail retained; origin-weighted",kept_origins=origins.tolist(),excluded_origins=[],
              windows_by_block=[len(g) for g in groups],status="OK" if n>=cfg.min_blocks else "INSUFFICIENT_BLOCK_SUPPORT")
    if not n:
        return info,None
    counts=np.array([[v.n for v in group] for group in supported])
    blocks_per=(counts>0).sum(0)
    info["blocks_per_state"]=blocks_per.tolist()
    full=pooled_moments(supported,np.ones(n),cfg)
    baseline=np.array([estimate(v,full[0],cfg)[0] for v in full])
    rng=np.random.default_rng(np.random.SeedSequence([cfg.seed,761]))
    boot=rng.multinomial(n,np.full(n,1/n),size=cfg.bootstrap)
    deviations=[]
    empty=np.zeros(cfg.prototypes+1,int)
    thresholds=[]
    replicate_counts=[]
    for weights in boot:
        joined=pooled_moments(supported,weights,cfg)
        thresholds.append(cfg.penalty*joined[0].energy/joined[0].n)
        replicate_counts.append([int(v.n) for v in joined])
        delta=[]
        for j,v in enumerate(joined):
            empty[j]+=int(v.n==0)
            if j and v.n<cfg.min_support and full[j].n<cfg.min_support:
                delta.append(delta[0])
            else:
                diff=estimate(v,joined[0],cfg)[0]-baseline[j]
                delta.append(float(np.abs(np.linalg.eigvalsh(diff)).max()))
        deviations.append(delta)
    epsilon=np.quantile(deviations,cfg.stability_quantile,axis=0)
    info.update(replicate_thresholds=thresholds,replicate_counts=replicate_counts,epsilon=epsilon.tolist(),bootstrap_repeats=cfg.bootstrap,empty_state_replicates=empty.tolist(),
                old_tau_matched_blocks=cfg.penalty*full[0].energy/full[0].n,
                block_estimator_ranks={name:[[q.shape[1] for q in frame] for frame in local_frame(full,cfg,e)]
                        for name,e in [('old',None),('empirical',epsilon)]})
    holdout=[]
    chronological=[]
    previous=None
    stability=[]
    for j,ix in enumerate(groups):
        if n>1:
            weights=np.ones(n)
            weights[j]=0
            train=pooled_moments(supported,weights,cfg)
            frame=local_frame(train,cfg)
            low=np.array([v.n for v in train])[proto[ix]]<cfg.min_support
            state=np.where(ood[ix]|low,0,proto[ix])
            if previous is not None:
                reference,previous_counts=previous
                prev_state=np.where(ood[ix]|(previous_counts[proto[ix]]<cfg.min_support),0,proto[ix])
                for a,b in set(zip(prev_state.tolist(),state.tolist())):
                    take=ix[(prev_state==a)&(state==b)]
                    for k,(u,v) in enumerate(zip(reference[a],frame[b])):
                        m0=m[take,k]
                        du=u@(u.T@m0)
                        dv=v@(v.T@m0)
                        residual=r[take]
                        ga=(2*residual*du-du**2).mean((1,2))
                        gb=(2*residual*dv-dv**2).mean((1,2))
                        stability.append(dict(previous_fold=j-1,fold=j,head=k,windows=len(take),
                               anchor="current omitted block; descriptive comparison only",**subspace(u,v),
                               output_rmse=float(np.mean((du-dv)**2)**.5),gain_sign_agreement=float((np.sign(ga)==np.sign(gb)).mean())))
            previous=frame,np.array([v.n for v in train])
            holdout.append(dict(origins=origins[ix].tolist(),dynamic=frame_score(frame,r[ix],m[ix],state),
                                parent=frame_score(frame,r[ix],m[ix],state*0),local_rate=float((state!=0).mean())))
        # Forward-only validation on all legal targets in this block, using all earlier complete targets.
        prev,purged,score=folds[j]
        fold=dict(train=origins[prev].tolist(),purged=origins[purged].tolist(),score=origins[score].tolist())
        if len(prev)>=cfg.min_support:
            train=accumulate(r,m,proto,ood,cfg,prev)
            frame=local_frame(train,cfg)
            state=np.where(ood[ix]|(np.array([v.n for v in train])[proto[ix]]<cfg.min_support),0,proto[ix])
            chronological.append(dict(**fold,status="OK",start=int(origins[ix[0]]),train_windows=len(prev),windows=len(ix),
                       dynamic=frame_score(frame,r[ix],m[ix],state),parent=frame_score(frame,r[ix],m[ix],state*0),
                       local_rate=float((state!=0).mean())))
        else:
            chronological.append(dict(**fold,status="INSUFFICIENT_TRAIN_WINDOWS",windows=len(ix),train_windows=len(prev),dynamic=None,parent=None,local_rate=None))
    info.update(block_deletion_sensitivity=holdout,later_blocks=chronological,adjacent_refit_stability=stability,note="Deletion retains overlapping training targets; forward folds purge crossing targets. Candidates fixed, previously selected on later S_select.")
    return info,epsilon


def subspace(u,v):
    u=u[:,np.linalg.norm(u,axis=0)>1e-7].astype("float64")
    v=v[:,np.linalg.norm(v,axis=0)>1e-7].astype("float64")
    cos=np.linalg.svd(u.T@v,compute_uv=False)
    return dict(ranks=[u.shape[1],v.shape[1]],rank_disagreement=u.shape[1]!=v.shape[1],
                angles_degrees=np.degrees(np.arccos(np.clip(cos,0,1))).tolist(),
                projector_distance=float(np.linalg.norm(u@u.T-v@v.T)),
                captured_target=float(np.square(cos).sum()/v.shape[1]) if v.shape[1] else None)
