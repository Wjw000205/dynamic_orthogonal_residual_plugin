"""Linear conditional-gain policy. Discovery, supervised router fit and selection are separate."""
import numpy as np
import torch
from torch import nn
from plugin import context
from settings import fingerprint


def fit_action_scores(z,gain,eligible,prototype,regularization=.001):
    z=np.asarray(z,dtype="float64");g=np.asarray(gain,dtype="float64")
    X=np.column_stack([np.ones(len(z)),z])
    beta=np.zeros((g.shape[1],X.shape[1]))
    for a in range(g.shape[1]):
        take=eligible[:,a]
        if take.any():
            x=X[take];pen=np.eye(x.shape[1])*regularization*len(x);pen[0,0]=0
            beta[a]=np.linalg.solve(x.T@x+pen,x.T@g[take,a])
    realized=np.where(eligible,g,g[:,1:2])
    mean=realized.mean(0)
    lookup=np.stack([realized[prototype==j].mean(0) if (prototype==j).any() else mean for j in range(g.shape[1]-1)])
    return beta,mean,lookup


class FrozenActionRouter(nn.Module):
    """Wrap a frozen fitted Plugin; action 0 is zero, 1 global, 2+ local. No labels in forward."""
    def __init__(self,plugin,beta,mean,lookup,policy,keep,enabled):
        super().__init__()
        self.plugin=plugin.eval().requires_grad_(False)
        self.policy=policy
        self.keep,self.enabled=keep,enabled
        for name,value in [("beta",beta),("average",mean),("lookup",lookup)]:
            self.register_buffer(name,torch.as_tensor(value,dtype=torch.float64))

        self.binding=self.identity()

    def identity(self):
        return fingerprint([self.plugin.dependency_id(),self.policy,self.keep,self.enabled,
               self.beta.detach().cpu().tolist(),self.average.detach().cpu().tolist(),self.lookup.detach().cpu().tolist()])

    def train(self,mode=True):
        super().train(mode)
        self.plugin.eval()
        return self

    @classmethod
    def load(cls,folder,policy):
        import json
        from native import sha
        from plugin import Plugin
        record=json.loads((folder/"gain_actions.json").read_text())
        if fingerprint({k:v for k,v in record.items() if k!="policy_id"})!=record.get("policy_id"):
            raise ValueError("gain-router policy identity mismatch")
        if sha(folder/"risk_bank.pt")!=record["bank_hash"]:
            raise ValueError("gain policy and discovery bank disagree")
        selected=next(p for p in record["policies"] if p["method"]==policy)
        return cls(Plugin.load(folder/"risk_bank.pt"),record["beta"],record["average"],record["lookup"],
                   policy,selected["r_stop_keep"],selected["confirm_on"]).eval()

    def forward(self,x,base_pred,return_aux=True):
        if self.binding!=self.identity():raise ValueError('stale gain-router binding')
        p=self.plugin
        j,dist,ood=p.route(x,base_pred)
        z=(context(x,base_pred,p.indices,p.cfg)-p.mean)/p.std
        eligible=torch.cat([torch.ones((len(x),2),device=x.device,dtype=torch.bool),
                            (~ood[:,None])&(p.support[1:]>=p.cfg.min_support)],1)
        score=None
        if self.policy=="linear_gain":
            score=z.double()@self.beta[:,1:].T+self.beta[:,0]
            action=score.masked_fill(~eligible,-torch.inf).argmax(1)
        elif self.policy=="constant":
            score=self.average.expand(len(x),-1)
            action=score.argmax(1)
        elif self.policy=="prototype_table":
            score=self.lookup[j]
            action=score.argmax(1)
        elif self.policy=="KMeans":
            action=j+1
        else:raise ValueError("unknown policy")
        action=torch.where(eligible.gather(1,action[:,None])[:,0],action,1)
        raw_action=action
        if not self.keep:action=torch.ones_like(action)
        if not self.enabled:action=torch.zeros_like(action)
        m=p.experts(x,base_pred,p.indices)
        def curves(a):
            q=p.q[(a-1).clamp_min(0)]
            return (q@(q.transpose(-1,-2)@m))*(a!=0)[:,None,None,None]
        v=curves(action);pred=base_pred+v.sum(1)
        if not return_aux:return pred
        return dict(prediction=pred,components=v,raw_components=curves(raw_action),correction=v.sum(1),action=action,
                    raw_action=raw_action,conditional_gain_prediction=score,eligible=eligible,prototype=j,ood=ood,distance=dist)
