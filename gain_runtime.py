"""Report-independent inference for monthly gain-bank-v1 checkpoints."""
import hashlib
import gzip
import json
from pathlib import Path

import torch

import gain_heads
from orthogonal_bands import cosine_basis

VERSION="gain-bank-v1"


def digest(path):
    with open(path,"rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest() if hasattr(hashlib,"file_digest") else hashlib.sha256(f.read()).hexdigest()


def order(canonical,supplied):
    supplied=tuple(supplied)
    if len(supplied)!=len(canonical) or set(supplied)!=set(canonical):
        raise ValueError("Missing, duplicate or unknown channel IDs")
    return [supplied.index(c) for c in canonical]


class Maps:
    """One or more policies, each with target-specific column owners and expert assignments."""
    def __init__(self,plans,device):
        self.names=list(plans)
        self.dct=cosine_basis(96,device=device)
        qs,owners,actions=[],[],[]
        for targets in plans.values():
            rotations,labels,choices=[],[],[]
            for t in targets:
                q=torch.tensor(t["q"],dtype=torch.float64)
                if q.shape!=(8,8) or not torch.allclose(q.T@q,torch.eye(8,dtype=q.dtype),atol=1e-9,rtol=0):
                    raise ValueError("Invalid low basis")
                owner=[-1]*96
                action=[0]*96
                for k,g in enumerate(t["groups"]):
                    j=g["action"]
                    if type(j)!=int or not 0<=j<len(gain_heads.NAMES) or type(g["enabled"])!=bool:
                        raise ValueError("Invalid action or gate")
                    if not g["cols"] or (g["enabled"] and not j):
                        raise ValueError("Invalid component")
                    for col in g["cols"]:
                        if not 0<=col<96 or owner[col]!=-1:
                            raise ValueError("Overlapping or invalid column")
                        owner[col]=k
                        action[col]=j if g["enabled"] else 0
                if min(owner)<0:
                    raise ValueError("Incomplete frame")
                rotations.append(q)
                labels.append(owner)
                choices.append(action)
            qs.append(torch.stack(rotations))
            owners.append(labels)
            actions.append(choices)
        self.q=torch.stack(qs).to(device)
        self.owner=torch.tensor(owners,device=device)
        self.action=torch.tensor(actions,device=device)

    def coefficients(self,experts):
        # experts [N,C,J,96] in DCT coordinates. Result [N,policy,C,96] in selected frame.
        lo=experts[:,None,:,:,:8]@self.q
        idx=self.action[None,:,:,None,:].expand(len(experts),-1,-1,1,-1)
        low=lo.gather(3,idx[...,:8])
        high=experts[:,None,:,:,8:].expand(-1,len(self.names),-1,-1,-1).gather(3,idx[...,8:])
        return torch.cat((low,high),-1).squeeze(3)

    def rotate_target(self,dct):
        lo=(dct[:,None,:,None,:8]@self.q).squeeze(3)
        return torch.cat((lo,dct[:,None,:,8:].expand(-1,len(self.names),-1,-1)),-1)

    def synthesize(self,a):
        lo=(a[...,:8].unsqueeze(-2)@self.q.mT).squeeze(-2)
        return torch.cat((lo,a[...,8:]),-1)@self.dct.T


class Predictor:
    def __init__(self,manifest,bundle,arm,device):
        self.manifest=manifest
        self.channels=manifest["channels"]
        if len(self.channels)!=21 or len(set(self.channels))!=21:
            raise ValueError("Invalid saved channel schema")
        self.device=device
        self.experts=gain_heads.load(bundle,device)
        self.plan=manifest["plans"][arm]
        if len(self.plan)!=len(self.channels):
            raise ValueError("Missing target plans")
        self.maps=Maps({arm:self.plan},device)

    @torch.inference_mode()
    def predict(self,X,B,channel_ids,target_ids,return_aux=False):
        ix=order(self.channels,channel_ids)
        ib=order(self.channels,target_ids)
        rev=order(target_ids,self.channels)
        if X.ndim!=3 or X.shape[1:]!=(336,21) or B.shape!=(len(X),96,21):
            raise ValueError("Expected aligned Weather X[N,336,21] and B[N,96,21]")
        x=X.to(self.device)[:,:,ix]
        b=B.to(self.device,dtype=torch.float64)[:,:,ib]
        a=self.maps.coefficients(self.experts(x,b))
        prediction=(b+self.maps.synthesize(a)[:,0].mT)[:,:,rev]
        if not return_aux:
            return prediction
        slots=int(self.maps.owner.max())+1
        components=[]
        ranks=[]
        enabled=[]
        for k in range(slots):
            mask=self.maps.owner==k
            components.append(self.maps.synthesize(a*mask)[:,0].mT[:,:,rev])
            ranks.append(mask.sum(-1)[0,rev])
            enabled.append((mask&(self.maps.action!=0)).any(-1)[0,rev])
        ranks=torch.stack(ranks,-1)
        enabled=torch.stack(enabled,-1)
        return dict(prediction=prediction,component_predictions=torch.stack(components,1),
                    final_coefficients=a[:,0].mT[:,:,rev],owner=self.maps.owner[0,rev],
                    ranks=ranks,K=(ranks>0).sum(-1),enabled=enabled,active_K=enabled.sum(-1),
                    active_rank=(ranks*enabled).sum(-1),plans=[self.plan[j] for j in rev],
                    expert_names=list(gain_heads.NAMES),month=self.manifest["fold"])


def bundle_from(folder,manifest):
    folder=Path(folder)
    bundle={}
    for path,key in [(folder.parent/"ridge.pt","ridge_sha"),(folder/"heads.pt","heads_sha")]:
        if digest(path)!=manifest[key]:
            raise ValueError("Mismatched expert checkpoint")
        bundle.update(torch.load(path,map_location="cpu",weights_only=True))
    return bundle


def read_plans(folder):
    with gzip.open(Path(folder)/"plans.json.gz","rt",encoding="utf8") as stream:
        return json.load(stream)


def load_predictor(folder,arm="dynamic",device="cpu"):
    folder=Path(folder)
    manifest=read_plans(folder)
    if manifest.get("version")!=VERSION or manifest.get("actions")!=list(gain_heads.NAMES):
        raise ValueError("Incompatible gain model version or action order")
    if arm not in manifest["plans"]:
        raise ValueError(f"Unknown policy {arm}")
    return Predictor(manifest,bundle_from(folder,manifest),arm,device)
