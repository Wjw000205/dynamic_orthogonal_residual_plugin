"""Offline, shared-channel projected residual proposals. No labels in forward."""
import json
import numpy as np
import torch
from sklearn.cluster import KMeans
from torch import nn
from torch.nn import functional as F


def stats(x):
    t = x.shape[1]
    mean = x.mean(1)
    std = x.std(1,unbiased=False)
    grid = torch.linspace(-1,1,t,device=x.device,dtype=x.dtype)
    centered = x-mean[:,None]
    slope = (centered*grid[None,:,None]).mean(1)/grid.square().mean().clamp_min(1e-8)
    diff = x.diff(dim=1)
    rms = diff.square().mean(1).sqrt() if t>1 else torch.zeros_like(mean)
    lag = (centered[:,:-1]*centered[:,1:]).mean(1)/(std.square()+1e-6) if t>1 else torch.zeros_like(mean)
    return torch.stack((mean,std,slope,rms,lag),-1)


def context(x,b,idx):
    y = x[:,:,idx]
    s,f = stats(y),stats(b)
    short = y[:,-max(1,y.shape[1]//4):].std(1,unbiased=False)
    v = torch.cat([s,f[:,:,:1]-y[:,-1,:,None],f[:,:,1:4],(short/(s[:,:,1]+1e-5)).unsqueeze(-1)],-1)
    return torch.cat([v.mean(1),v.std(1,unbiased=False)],-1)


def mlp(n,d,out):
    return nn.Sequential(nn.Linear(n,d),nn.GELU(),nn.Dropout(.1),nn.Linear(d,out))


def query(x,b,idx):
    pos = torch.linspace(0,1,b.size(1),device=b.device).expand_as(b.transpose(1,2)).transpose(1,2)
    return torch.stack([b,b-x[:,-1:,idx],b.diff(dim=1,prepend=b[:,:1]),pos],-1)


def pooled(y):
    n,c,l = y.shape
    pool = lambda z: F.adaptive_avg_pool1d(z.reshape(n*c,1,l),16).reshape(n,c,16)
    mean = pool(y)
    return torch.cat([mean,(pool(y.square())-mean.square()).clamp_min(0).sqrt()],-1)


class Candidates(nn.Module):
    def __init__(self,d=32):
        super().__init__()
        self.conv = nn.ModuleList([nn.Conv1d(n,d,3,dilation=rate) for n,rate in zip([2,d,d],[1,2,4])])
        self.local = nn.Linear(d*2,d)
        self.long = mlp(32,d,d)
        self.phi = mlp(5,d,d)
        self.cross = mlp(d+5,d,d)
        self.heads = nn.ModuleList(mlp(d+4,d,1) for _ in range(3))

    def forward(self,x,b,idx):
        y = x[:,:,idx].transpose(1,2)
        n,c,_ = y.shape
        recent = y[:,:,-96:].reshape(n*c,1,-1)
        z = torch.cat([recent,recent.diff(dim=-1,prepend=recent[:,:,:1])],1)
        for layer in self.conv:
            z = F.gelu(layer(F.pad(z,(2*layer.dilation[0],0))))
        local = self.local(torch.cat([z[:,:,-1],z.mean(-1)],1)).reshape(n,c,-1)
        long = self.long(pooled(y))
        summaries = stats(x)
        glob = self.phi(summaries).mean(1,keepdim=True).expand(-1,c,-1)
        cross = self.cross(torch.cat([summaries[:,idx],glob],-1))
        queries = query(x,b,idx)
        curves = []
        for head,view in zip(self.heads,[local,long,cross]):
            history = view[:,None].expand(-1,b.size(1),-1,-1)
            curves.append(head(torch.cat([history,queries],-1)).squeeze(-1))
        return torch.stack(curves,1)


class Direct(nn.Module):
    def __init__(self,width=96):
        super().__init__()
        self.net = mlp(32+96+5+5+4,width,1)

    def forward(self,x,b,idx):
        y = x[:,:,idx].transpose(1,2)
        summary = stats(x)
        recent = y[:,:,-96:]
        history = torch.cat([pooled(y),F.pad(recent,(96-recent.size(-1),0)),
                             summary[:,idx],summary.mean(1,keepdim=True).expand(-1,len(idx),-1)],-1)
        inp = torch.cat([history[:,None].expand(-1,b.size(1),-1,-1),query(x,b,idx)],-1)
        return self.net(inp).squeeze(-1)[:,None]


class Plugin(nn.Module):
    def __init__(self,h,target_indices,meta=None,seed=2027):
        super().__init__()
        self.indices = tuple(target_indices)
        if h<1 or not self.indices or min(self.indices)<0 or len(set(self.indices))!=len(self.indices):
            raise ValueError("Expected a positive horizon and distinct target column indices")
        self.h,self.seed,self.meta = h,seed,meta or {}
        self.experts = Candidates()
        for key,value in dict(centers=torch.zeros(4,20),mean=torch.zeros(20),std=torch.ones(20),
                              cutoff=torch.tensor(0.),nproto=torch.tensor(0),support=torch.zeros(5,dtype=torch.long),
                              q=torch.zeros(5,3,h,min(8,h)),mask=torch.zeros(5,3,min(8,h),dtype=torch.bool),
                              enabled=torch.tensor(True)).items():
            self.register_buffer(key,value)

    @torch.no_grad()
    def fit_router(self,features):
        self.mean.copy_(features.mean(0))
        self.std.copy_(features.std(0,unbiased=False).clamp_min(1e-5))
        z = (features-self.mean)/self.std
        n = min(4,max(1,len(z)//64),len(torch.unique(z,dim=0)))
        km = KMeans(n_clusters=n,random_state=self.seed,n_init=10).fit(z.cpu().numpy())
        self.centers[:n].copy_(torch.from_numpy(km.cluster_centers_))
        self.nproto.fill_(n)
        self.cutoff.copy_(torch.quantile(torch.cdist(z,self.centers[:n]).min(1).values,.99))

    def route(self,x,b):
        z = (context(x,b,self.indices)-self.mean)/self.std
        if not int(self.nproto):
            return b.new_zeros(len(b),dtype=torch.long),b.new_zeros(len(b)),b.new_ones(len(b),dtype=torch.bool)
        dist,cluster = torch.cdist(z,self.centers[:int(self.nproto)],compute_mode="donot_use_mm_for_euclid_dist").min(1)
        return cluster+1,dist,dist>self.cutoff

    def forward(self,x,base_pred,x_time=None,future_time=None,known_future_cov=None,target_indices=None,
                x_mask=None,return_aux=True):
        b = base_pred
        if x.ndim!=3 or b.shape!=(len(x),self.h,len(self.indices)) or (
                target_indices is not None and tuple(target_indices)!=self.indices):
            raise ValueError("shape or target order disagrees with calibration")
        if x_mask is not None and not x_mask.all():
            raise ValueError("missing observations require upstream imputation")
        m = self.experts(x,b,self.indices)
        j,dist,ood = self.route(x,b)
        low = self.support[j]<64
        selected = j.masked_fill(ood|low,0)
        q,mask = self.q[selected],self.mask[selected]
        coef = torch.einsum("bkhr,bkhc->bkrc",q,m)
        raw = torch.einsum("bkhr,bkrc->bkhc",q,coef)
        active = raw*self.enabled
        pred = b+active.sum(1)
        if not return_aux:
            return pred
        reason = torch.where(ood,1,torch.where(low,2,torch.where(~mask.any((1,2)),3,0)))
        return dict(prediction=pred,base_prediction=b,correction=active.sum(1),components=active,
                    raw_components=raw,raw_correction=raw.sum(1),raw_prediction=b+raw.sum(1),
                    candidate_predictions=m,coefficients=coef*self.enabled,coefficient_mask=mask & self.enabled,
                    state_id=selected,prototype_id=j,routing_distance=dist,effective_ranks=mask.sum(-1)*self.enabled,
                    fallback_reason=reason,geometry_version=self.meta.get("geometry_version","unfitted"),
                    geometry_columns=q,gate_enabled=self.enabled,raw_coefficients=coef)

    def save(self,path):
        torch.save(dict(h=self.h,indices=self.indices,seed=self.seed,meta=json.loads(json.dumps(self.meta)),state=self.state_dict()),path)

    @classmethod
    def load(cls,path):
        data = torch.load(path,map_location="cpu",weights_only=True)
        obj = cls(data["h"],data["indices"],data["meta"],data["seed"])
        obj.load_state_dict(data["state"])
        return obj.eval()


def explain_prediction(output, geometry_bank):
    return dict(components=output["components"],rank=output["effective_ranks"],
                geometry_version=output["geometry_version"], support=geometry_bank.support[output["state_id"]],
                state=output["state_id"],fallback=output["fallback_reason"],
                calibration=geometry_bank.meta.get("geometry_diagnostics"))


def evaluate_explanation(output,y_future):
    r = y_future-output["base_prediction"]
    v,q = output["components"],output["geometry_columns"]
    gain = (2*r[:,None]*v-v.square()).mean((-1,-2))
    projected = q@(q.transpose(-1,-2)@r[:,None])
    return dict(gain=gain,residual_components=projected,complement=r-projected.sum(1),
                attribution_error=(r.square().mean((1,2))-(y_future-output["prediction"]).square().mean((1,2))-gain.sum(1)).abs())
