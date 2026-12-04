"""Bounded per-executed-state discovery search. Groups contain stable rotated-column indices."""
import copy
import torch
from evaluate_v04 import digest
from plugin import project_candidates
from settings import fingerprint
from train_v06 import cache,clock


def canonical(groups):
    return tuple(sorted(tuple(sorted(g)) for g in groups if len(g)))


def edits(plan,cap):
    out=set()
    for i,g in enumerate(plan):
        rest=[v for j,v in enumerate(plan) if j!=i]
        for j,t in enumerate(rest):
            others=rest[:j]+rest[j+1:]
            out.add(canonical([*others,g+t]))
            for col in g:
                out.add(canonical([*others,tuple(a for a in g if a!=col),(*t,col)]))
        if len(g)>1 and len(plan)<cap:
            mid=(len(g)+1)//2
            out.add(canonical([*rest,g[:mid],g[mid:]]))
            for col in g: out.add(canonical([*rest,(col,),tuple(a for a in g if a!=col)]))
    out.discard(plan)
    return sorted(out)


@torch.no_grad()
def fit_partition(parent,discovery_ds,expected_discovery_hash,cap=8):
    if cap>parent.spec.max_components or cap<1: raise ValueError("invalid partition cap")
    data_id=digest(*discovery_ds.tensors)
    if data_id!=expected_discovery_hash: raise ValueError("unexpected discovery split")
    if parent.stage not in ("SELECTED_ON","SELECTED_OFF"):
        raise ValueError("partition discovery requires a selected parent")
    parent.gate()
    started=clock()
    child=copy.deepcopy(parent).requires_grad_(False).eval()
    child.mark_ready(fingerprint([parent.dependency_id(),data_id,"partition_search_v1",cap]))
    ctx,query,state,b,y=cache(parent,discovery_ds)
    z=parent.predictor.features(torch.cat((ctx[:,None].expand(-1,parent.h,-1,-1),query),-1))
    u=parent.rotated()
    logs=[]
    for j,r in enumerate(parent.ranks):
        assignment=parent.owner[j,:r].tolist()
        plan=canonical([tuple(i for i,s in enumerate(assignment) if s==k) for k in sorted(set(assignment))])
        take=state==j
        n=int(take.sum())
        log=dict(state=j,n=n,initial=plan,accepted=[],rounds=[])
        logs.append(log)
        if n<parent.cfg.min_support or not r:
            log.update(status="INSUFFICIENT_STATE_SUPPORT" if n<parent.cfg.min_support else "EMPTY_UNION",final=plan)
            continue
        zz,xx,pos,bb,yy=z[take],ctx[take],query[take,:,0,3],b[take],y[take].double()
        memo={}
        def score(candidate):
            if candidate not in memo:
                mask=torch.zeros(len(candidate),u.shape[-1],device=u.device,dtype=torch.bool)
                for k,cols in enumerate(candidate): mask[k,list(cols)]=True
                q=(u[j][None]*mask[:,None,:]).expand(n,-1,-1,-1)
                m,_=parent.predictor(zz,xx,pos,q,mask.expand(n,-1,-1))
                _,v=project_candidates(q,m)
                risk=float((yy-(bb+v.sum(1)).double()).square().mean())
                memo[candidate]=(risk+.001*len(candidate),risk)
            return memo[candidate]
        current,risk=score(plan)
        log.update(initial_J=current,initial_mse=risk)
        for _ in range(6):
            candidates=edits(plan,cap)
            if not candidates: break
            tested=[dict(plan=c,J=score(c)[0],raw_mse=score(c)[1]) for c in candidates]
            log["rounds"].append(tested)
            best=min(tested,key=lambda rec:(rec["J"],rec["plan"]))
            if best["J"]>=current: break
            plan,current=best["plan"],best["J"]
            log["accepted"].append(best)
        if log["accepted"]:
            child.owner[j].fill_(-1)
            for k,cols in enumerate(plan): child.owner[j,list(cols)]=k
        log.update(final=plan,final_J=current,final_mse=score(plan)[1],distinct_evaluations=len(memo),status="OK")
    child.validate()
    return child,dict(discovery_hash=data_id,seconds=clock()-started,states=logs,
                      parent_selection=parent.selection["id"],parent_dependency=parent.dependency_id())
