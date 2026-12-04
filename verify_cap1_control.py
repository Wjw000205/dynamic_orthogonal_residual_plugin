"""Checks on actual CAP1 sources and selected predictors, without optimizer steps."""
import copy
import torch

from audit_cap1_control import OUT, SEEDS, dest, load_best, read, sha, write
from component_v06 import COORDINATE_READOUT, ComponentPlugin
from evaluate_v04 import digest
from experiment import DEVICE
from factorial_v02 import generate
from fit_cap1_control import frozen
from study_v02 import tensor_hash
from train_v06 import cache, losses, source
from verify_v06 import coeff_loss


def close(a,b):
    torch.testing.assert_close(a,b,atol=3e-5,rtol=2e-5)
    return float((a.detach()-b.detach()).abs().max())


@torch.no_grad()
def spectrum(p, packed):
    ctx, query, routed = packed[:3]
    rows = []
    for state,rank in enumerate(p.ranks):
        if rank == 0:
            continue
        # Evaluate every select input in each state, including the global fallback.
        state_ids = torch.full_like(routed,state)
        matrices = []
        grams = []
        for ids in torch.arange(len(ctx),device=DEVICE).split(64):
            _,q,mask,_,_,_,features = p.compute(ctx[ids],query[ids],state_ids[ids])
            keep = mask[0,0]
            assert int(keep.sum()) == rank
            qt = q[:,0,:,keep].transpose(1,2).double()
            a = features[:,0,keep].transpose(1,2).double()
            close(a[...,:p.h],qt[:,None].expand_as(a[...,:p.h]))
            eye = torch.eye(rank,dtype=qt.dtype,device=DEVICE)
            gram = close(qt@qt.mT,eye.expand(len(ids),-1,-1))
            tail = a[...,p.h:]
            identity = close(a@a.mT,eye+tail@tail.mT)
            matrices.append(torch.linalg.svdvals(a))
            grams.append((gram,identity))
        sv = torch.cat(matrices)
        numeric = (sv>64*torch.finfo(torch.float32).eps*sv[...,:1]).sum(-1)
        assert (numeric==rank).all() and float(sv.min()) >= 1-3e-5
        rows.append(dict(state=state,n_inputs=len(ctx),routed_n=int((routed==state).sum()),target_rank=rank,
                         numerical_rank_min=int(numeric.min()),numerical_rank_max=int(numeric.max()),
                         sigma_min=float(sv.min()),sigma_max=float(sv.max()),sigma_min_minus_one=float(sv.min()-1),
                         worst_condition=float((sv[...,0]/sv[...,-1]).max()),
                         max_QtQ_error=max(x for x,_ in grams),max_AAt_identity_error=max(y for _,y in grams)))
    return rows


def contracts(p, packed):
    ctx,query,state,b,y = (v[:64] for v in packed)
    _,q,_,m,_,v,_ = p.compute(ctx,query,state)
    r = y-b
    u = p.union[state]
    omission = (r-u@(u.mT@r)).square().mean()
    space = coeff_loss(q,m,r)
    risk = (b+v.sum(1)-y).square().mean()
    params = list(p.predictor.parameters())
    gradients = torch.autograd.grad(risk,params,retain_graph=True)
    target = torch.autograd.grad(space,params)
    errors = dict(risk_identity=close(risk,omission+space),
                  shared_gradient_max=max(close(a,b) for a,b in zip(gradients,target)),
                  membership=close(v,q@(q.mT@v)))
    with torch.no_grad():
        gauge = copy.deepcopy(p)
        turn = p.union.new_tensor([[.8,-.6],[.6,.8]])
        gauge.union[:,:,:2] = p.union[:,:,:2]@turn
        errors["within_component_basis"] = close(v,gauge.compute(ctx,query,state)[5])
    return errors


@torch.no_grad()
def verify_selection():
    results = []
    for seed in SEEDS:
        root = dest(seed)
        payload = load_best(root/"best.pt")
        best = ComponentPlugin.restore(payload["model"]).to(DEVICE)
        selected = ComponentPlugin.load(root/"selected.pt").to(DEVICE)
        ds = generate(4,seed,"core")[0]["select"][0]
        scores = losses(best,cache(best,ds))
        assert best.selection is None
        best.select(scores[:,0],scores[:,1],ds.tensors[3].numpy())
        assert best.selection == selected.selection == read(root/"selection.json")["selection"]
        assert best.dependency_id() == selected.dependency_id()
        x,b = (v[:64].to(DEVICE) for v in ds.tensors[:2])
        error = close(best(x,b)["prediction"],selected(x,b,return_aux=False))
        results.append(dict(seed=seed,source="full S_select replay from unselected best",
                            selection=best.selection,max_reload_prediction_error=error,
                            best_sha=sha(root/"best.pt"),selected_sha=sha(root/"selected.pt")))
    write(OUT/"selection_replay.json",results)


def main():
    results,checks = [],[]
    for seed in SEEDS:
        parent,_ = source(seed)
        torch.manual_seed(seed+6000)
        initial = ComponentPlugin.from_legacy(parent,1,version=COORDINATE_READOUT)
        selected = ComponentPlugin.load(dest(seed)/"selected.pt").to(DEVICE)
        matching = read(dest(seed)/"matching.json")
        assert tensor_hash(initial.predictor)==matching["initial_shared"]
        packed = cache(initial,generate(4,seed,"core")[0]["select"][0])
        assert digest(*packed)==matching["encoded_hashes"]["select"]
        assert frozen(initial)==frozen(selected)
        before, after = frozen(initial), frozen(selected)
        assert all(torch.count_nonzero(a)==0 for p in (initial,selected) for a in p.rotations)
        for stage,p in (("initial",initial),("selected",selected)):
            for row in spectrum(p,packed):
                results.append(dict(seed=seed,stage=stage,**row))
        checks.append(dict(seed=seed,selected_sha=sha(dest(seed)/"selected.pt"),before=before,after=after,
                           rotations_max_abs=max(float(a.detach().abs().max()) for a in selected.rotations),
                           **contracts(selected,packed)))
    write(OUT/"readout_spectrum.json",dict(input="all 512 S_select inputs crossed with each positive-rank state",
          threshold="64 * eps32 * sigma_max per matrix",arithmetic="FP32 forward, FP64 diagnostic SVD",rows=results))
    write(OUT/"frozen_checks.json",checks)


if __name__=="__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--selection-only",action="store_true")
    if not parser.parse_args().selection_only:
        main()
    verify_selection()

