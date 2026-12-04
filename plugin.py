"""Offline, shared-channel projected residual proposals. No labels in forward."""
import hashlib
from dataclasses import asdict
from settings import Config, legacy_exact, fingerprint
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


def context(x,b,idx,cfg=None):
    if cfg is not None and cfg.context_window:
        x=x[:,-cfg.context_window:]
    y = x[:,:,idx]
    s,f = stats(y),stats(b)
    short = y[:,-max(1,y.shape[1]//4):].std(1,unbiased=False)
    v = torch.cat([s,f[:,:,:1]-y[:,-1,:,None],f[:,:,1:4],(short/(s[:,:,1]+1e-5)).unsqueeze(-1)],-1)
    return torch.cat([v.mean(1),v.std(1,unbiased=False)],-1)


def mlp(n,d,out,dropout=.1):
    return nn.Sequential(nn.Linear(n,d),nn.GELU(),nn.Dropout(dropout),nn.Linear(d,out))


def query(x,b,idx):
    pos = torch.linspace(0,1,b.size(1),device=b.device).expand_as(b.transpose(1,2)).transpose(1,2)
    return torch.stack([b,b-x[:,-1:,idx],b.diff(dim=1,prepend=b[:,:1]),pos],-1)


def project_candidates(q, candidates):
    coefficients = torch.einsum("bkhr,bkhc->bkrc", q, candidates)
    components = torch.einsum("bkhr,bkrc->bkhc", q, coefficients)
    return coefficients, components


def pooled(y,bins=16):
    n,c,l = y.shape
    pool = lambda z: F.adaptive_avg_pool1d(z.reshape(n*c,1,l),bins).reshape(n,c,bins)
    mean = pool(y)
    return torch.cat([mean,(pool(y.square())-mean.square()).clamp_min(0).sqrt()],-1)


def channel_summary(x, embedding, ids=None):
    summary=stats(x)
    if embedding is None:
        return summary
    if ids is None:
        ids=torch.arange(x.size(-1),device=x.device)
    if len(ids)!=x.size(-1):
        raise ValueError("channel identity count")
    tokens=embedding(torch.as_tensor(ids,device=x.device)).expand(len(x),-1,-1)
    return torch.cat([summary,tokens],-1)


class Candidates(nn.Module):
    def __init__(self,cfg=None,channels=1):
        super().__init__()
        self.cfg=cfg or legacy_exact()
        d=self.cfg.hidden_dim
        drop=self.cfg.dropout
        e=self.cfg.identity_dim if self.cfg.cross_view=="identity" else 0
        width=d
        if self.cfg.cross_view=="matched_anonymous":
            # Match the two identity-conditioned MLPs plus learned embedding.
            extra=self.cfg.identity_dim*(2*d+channels)
            width=d+round(extra/(2*(5+d+1)+d))
        self.embedding=nn.Embedding(channels,e) if e else None
        self.conv = nn.ModuleList([nn.Conv1d(n,d,3,dilation=rate) for n,rate in zip([2,d,d],[1,2,4])])
        self.local = nn.Linear(d*2,d)
        self.long = mlp(2*self.cfg.bins,d,d,drop)
        self.phi = mlp(5+e,width,d,drop)
        self.cross = mlp(d+5+e,width,d,drop)
        self.heads = nn.ModuleList(mlp(d+4,d,1,drop) for _ in range(3))

    def encode_views(self,x,idx,heads,channel_ids=None):
        y=x[:,:,idx].transpose(1,2)
        n,c,_=y.shape
        views={}
        if 0 in heads:
            recent=y[:,:,-self.cfg.local_length:].reshape(n*c,1,-1)
            z=torch.cat([recent,recent.diff(dim=-1,prepend=recent[:,:,:1])],1)
            for layer in self.conv:
                z=F.gelu(layer(F.pad(z,(2*layer.dilation[0],0))))
            views[0]=self.local(torch.cat([z[:,:,-1],z.mean(-1)],1)).reshape(n,c,-1)
        if 1 in heads:
            views[1]=self.long(pooled(y,self.cfg.bins))
        if 2 in heads:
            summaries=channel_summary(x,self.embedding,channel_ids)
            glob=self.phi(summaries).mean(1,keepdim=True).expand(-1,c,-1)
            views[2]=self.cross(torch.cat([summaries[:,idx],glob],-1))
        return views

    def reset_heads(self,h,kind,dim,seed):
        if kind not in ("scalar","dct") or not 1<=dim<=h:
            raise ValueError("invalid frozen-encoder head")
        d=self.cfg.hidden_dim
        # Local CPU stream leaves encoder initialization and outer RNG unchanged.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            self.heads=nn.ModuleList(mlp(d+4,d,1 if kind=="scalar" else dim,self.cfg.dropout) for _ in range(3))
        if kind=="dct":
            t=torch.arange(h,dtype=torch.float64)[:,None]+.5
            basis=(2/h)**.5*torch.cos(torch.pi*t*torch.arange(dim)/h)
            basis[:,0]/=2**.5
            self.register_buffer("time_basis",basis.float())
        self.decoder_kind=kind

    def decode(self,views,queries,heads):
        curves=[]
        for k in heads:
            history=views[k][:,None].expand(-1,queries.size(1),-1,-1)
            inputs=torch.cat([history,queries],-1)
            if getattr(self,"decoder_kind","scalar")=="dct":
                # The final affine map commutes with mean pooling; avoid H copies of each coefficient.
                hidden=self.heads[k][:3](inputs).mean(1)
                coeff=self.heads[k][3](hidden)
                curves.append(torch.einsum("hr,bcr->bhc",self.time_basis,coeff))
            else:
                curves.append(self.heads[k](inputs).squeeze(-1))
        return torch.stack(curves,1)

    def proposals(self,x,b,idx,heads,channel_ids=None):
        return self.decode(self.encode_views(x,idx,heads,channel_ids),query(x,b,idx),heads)

    def forward(self,x,b,idx,channel_ids=None):
        return self.proposals(x,b,idx,(0,1,2),channel_ids)


class Direct(nn.Module):
    def __init__(self,width=96,cfg=None,channels=1):
        super().__init__()
        self.cfg=cfg or legacy_exact()
        e=self.cfg.identity_dim if self.cfg.cross_view=="identity" else 0
        self.embedding=nn.Embedding(channels,e) if e else None
        augmented=self.cfg.cross_view!="anonymous"
        self.phi=mlp(5+e,self.cfg.hidden_dim,self.cfg.hidden_dim,self.cfg.dropout) if augmented else nn.Identity()
        features=2*self.cfg.bins+self.cfg.local_length+5+e+(self.cfg.hidden_dim if augmented else 5)+4
        self.net = mlp(features,width,1,self.cfg.dropout)

    def forward(self,x,b,idx,channel_ids=None):
        y = x[:,:,idx].transpose(1,2)
        summary = channel_summary(x,self.embedding,channel_ids)
        recent = y[:,:,-self.cfg.local_length:]
        history = torch.cat([pooled(y,self.cfg.bins),F.pad(recent,(self.cfg.local_length-recent.size(-1),0)),
                             summary[:,idx],self.phi(summary).mean(1,keepdim=True).expand(-1,len(idx),-1)],-1)
        inp = torch.cat([history[:,None].expand(-1,b.size(1),-1,-1),query(x,b,idx)],-1)
        return self.net(inp).squeeze(-1)[:,None]


class Plugin(nn.Module):
    def __init__(self,h,target_indices,meta=None,seed=2027,cfg=None):
        super().__init__()
        self.indices = tuple(target_indices)
        if h<1 or not self.indices or min(self.indices)<0 or len(set(self.indices))!=len(self.indices):
            raise ValueError("Expected a positive horizon and distinct target column indices")
        self.cfg=cfg or legacy_exact(seed)
        self.h,self.seed,self.meta = h,self.cfg.seed,meta or {}
        columns=self.meta.get("columns")
        if columns is not None and (len(set(columns))!=len(columns) or max(self.indices)>=len(columns)):
            raise ValueError("invalid channel schema")
        channels=len(columns) if columns else max(self.indices)+1
        self.experts = Candidates(self.cfg,channels)
        if 'decoder' in self.meta:
            self.experts.reset_heads(h,**self.meta['decoder'])
        j=self.cfg.prototypes
        rank=min(self.cfg.rank_cap,h)
        self.calibration=None
        self.stage='UNFITTED'
        self.selection=None
        self.discovery=None
        self.frame_policy='routed'
        for key,value in dict(centers=torch.zeros(j,20),mean=torch.zeros(20),std=torch.ones(20),
                              cutoff=torch.tensor(0.),nproto=torch.tensor(0),block_support=torch.zeros(j+1,dtype=torch.long),support=torch.zeros(j+1,dtype=torch.long),
                              q=torch.zeros(j+1,3,h,rank),mask=torch.zeros(j+1,3,rank,dtype=torch.bool),
                              enabled=torch.tensor(False)).items():
            self.register_buffer(key,value)

    def dependency_id(self):
        sha=hashlib.sha256()
        for name,value in sorted(self.state_dict().items()):
            if name!="enabled":
                sha.update(name.encode())
                sha.update(value.detach().cpu().contiguous().numpy().tobytes())
        schema={k:self.meta.get(k) for k in ("checkpoint_hash","native_config_id","target_indices","columns","targets","L","H","scale","scaler_mean","scaler_scale","files","splits")}
        return fingerprint([sha.hexdigest(),self.cfg.digest,self.indices,self.h,schema,self.discovery,self.frame_policy])

    def mark_ready(self,discovery):
        if not discovery:
            raise ValueError("geometry discovery identity required")
        self.discovery=discovery
        self.stage="GEOMETRY_READY_UNSELECTED"
        self.selection=None
        self.enabled.fill_(False)

    def select(self,base_loss,raw_loss,origins,policy="strict_positive_per_origin_S_select_v1"):
        if self.stage not in ("GEOMETRY_READY_UNSELECTED","SELECTED_ON","SELECTED_OFF") or not self.discovery:
            raise ValueError("select requires identified fitted geometry")
        a,b=np.asarray(base_loss,dtype=float),np.asarray(raw_loss,dtype=float)
        origins=np.asarray(origins)
        if policy!="strict_positive_per_origin_S_select_v1" or a.ndim!=1 or not len(a) or b.shape!=a.shape or origins.shape!=a.shape or not np.isfinite([a,b]).all() or np.any(np.diff(origins)<=0):
            raise ValueError("invalid selection record")
        split=self.meta.get("splits",{}).get("select")
        if split and not np.array_equal(origins,np.arange(split["start"],split["start"]+split["used"])):
            raise ValueError("selection origins disagree with cache")
        on=bool(b.mean()<a.mean())
        record=dict(policy=policy,origin_hash=fingerprint(origins.tolist()),loss_hash=hashlib.sha256(a.tobytes()+b.tobytes()).hexdigest(),n=len(a),base=float(a.mean()),raw=float(b.mean()),
                    dependencies=self.dependency_id(),enabled=on)
        self.selection=dict(record,id=fingerprint(record))
        self.stage="SELECTED_ON" if on else "SELECTED_OFF"
        self.enabled.fill_(on)
        return on

    def gate(self):
        if self.stage=="LEGACY_REPLAY_UNBOUND":
            return bool(self.enabled)
        if self.stage.startswith("SELECTED_"):
            record=self.selection or {}
            valid=(record.get("id")==fingerprint({k:v for k,v in record.items() if k!="id"}) and
                   record.get("dependencies")==self.dependency_id() and
                   bool(record.get("enabled"))==(self.stage=="SELECTED_ON")==bool(self.enabled))
            if not valid:
                raise ValueError("selection binding no longer matches deployment dependencies")
            return self.stage=="SELECTED_ON"
        return False

    @torch.no_grad()
    def fit_router(self,features):
        self.mean.copy_(features.mean(0))
        self.std.copy_(features.std(0,unbiased=False).clamp_min(1e-5))
        z = (features-self.mean)/self.std
        n = min(self.cfg.prototypes,max(1,len(z)//self.cfg.min_support),len(torch.unique(z,dim=0)))
        km = KMeans(n_clusters=n,random_state=self.seed,n_init=10).fit(z.cpu().numpy())
        self.centers[:n].copy_(torch.from_numpy(km.cluster_centers_))
        self.nproto.fill_(n)
        self.cutoff.copy_(torch.quantile(torch.cdist(z,self.centers[:n]).min(1).values,self.cfg.ood_quantile))

    def route(self,x,b):
        z = (context(x,b,self.indices,self.cfg)-self.mean)/self.std
        if not int(self.nproto):
            return b.new_zeros(len(b),dtype=torch.long),b.new_zeros(len(b)),b.new_ones(len(b),dtype=torch.bool)
        dist,cluster = torch.cdist(z,self.centers[:int(self.nproto)],compute_mode="donot_use_mm_for_euclid_dist").min(1)
        return cluster+1,dist,dist>self.cutoff

    def _canonical_inputs(self,x,base_pred,target_indices,x_mask,channel_ids):
        b = base_pred
        if channel_ids is not None:
            ids=tuple(int(i) for i in channel_ids)
            if sorted(ids)!=list(range(x.size(-1))):
                raise ValueError("channel IDs must form a bijection of the fitted entities")
            if target_indices is not None and tuple(ids[i] for i in target_indices)!=self.indices:
                raise ValueError("target entity mismatch")
            x=x[:,:,np.argsort(ids).tolist()]
            target_indices=self.indices
        if x.ndim!=3 or b.shape!=(len(x),self.h,len(self.indices)) or (
                target_indices is not None and tuple(target_indices)!=self.indices):
            raise ValueError("shape or target order disagrees with calibration")
        if x_mask is not None and not x_mask.all():
            raise ValueError("missing observations require upstream imputation")
        if self.meta.get("columns") and x.size(-1)!=len(self.meta["columns"]):
            raise ValueError("channel count differs from fitted schema")
        return x,b

    def prepare_inference(self):
        from inference_v04 import PreparedPlugin
        return PreparedPlugin(self)

    def forward(self,x,base_pred,x_time=None,future_time=None,known_future_cov=None,target_indices=None,
                x_mask=None,return_aux=True,channel_ids=None):
        return self._predict(self.gate(),x,base_pred,x_time,future_time,known_future_cov,target_indices,
                             x_mask,return_aux,channel_ids)

    def _predict(self,gate,x,base_pred,x_time=None,future_time=None,known_future_cov=None,target_indices=None,
                x_mask=None,return_aux=True,channel_ids=None):
        x,b = self._canonical_inputs(x,base_pred,target_indices,x_mask,channel_ids)
        if not return_aux and not gate:
            return b
        if self.frame_policy=="global" and not return_aux:
            j=torch.zeros(len(x),dtype=torch.long,device=b.device)
            dist=b.new_zeros(len(x))
            ood=j.bool()
        else:
            j,dist,ood = self.route(x,b)
        low = self.support[j]<self.cfg.min_support
        selected = j.masked_fill(ood|low,0)
        if self.frame_policy=="global":
            selected=torch.zeros_like(j)
        q,mask = self.q[selected],self.mask[selected]
        q=q*mask[:,:,None,:]
        if not return_aux and not self.training:
            # A tensor-only path: no uncomputed diagnostics are returned.
            active=mask.any(-1)
            code=(active*active.new_tensor([1,2,4],dtype=torch.long)).sum(-1)
            pred=b.clone()
            for group in torch.unique(code).tolist():
                heads=[k for k in range(3) if group & (1<<k)]
                if not heads:
                    continue
                take=code==group
                candidates=self.experts.proposals(x[take],b[take],self.indices,heads)
                u=q[take][:,heads]
                pred[take]+=(u@(u.transpose(-1,-2)@candidates)).sum(1)
            return pred
        m=self.experts(x,b,self.indices)
        coef,raw = project_candidates(q,m)
        active = raw*gate
        pred = b+active.sum(1)
        if not return_aux:
            return pred
        reason = torch.where(ood,1,torch.where(low,2,torch.where(~mask.any((1,2)),3,0)))
        return dict(prediction=pred,base_prediction=b,correction=active.sum(1),components=active,
                    raw_components=raw,raw_correction=raw.sum(1),raw_prediction=b+raw.sum(1),
                    candidate_predictions=m,coefficients=coef*gate,coefficient_mask=mask & gate,
                    state_id=selected,prototype_id=j,routing_distance=dist,effective_ranks=mask.sum(-1)*gate,
                    fallback_reason=reason,geometry_version=self.meta.get("geometry_version","unfitted"),
                    support=self.support[selected],block_support=self.block_support[selected],
                    trigger_ood=ood,trigger_low_support=low,trigger_zero_rank=~mask.any((1,2)),
                    channel_identity_mapping=self.meta.get("columns"),raw_geometry_columns=q,geometry_columns=q if gate else torch.zeros_like(q),gate_enabled=gate,deployment_stage=self.stage,raw_coefficients=coef)

    def save(self,path):
        self.gate()
        torch.save(dict(deployment=dict(stage=self.stage,selection=self.selection,discovery=self.discovery,frame_policy=self.frame_policy),h=self.h,indices=self.indices,seed=self.seed,meta=json.loads(json.dumps(self.meta)),state=self.state_dict(),config=asdict(self.cfg),config_hash=self.cfg.digest,
                        calibration=self.calibration),path)

    @classmethod
    def load(cls,path,expected=None,legacy_replay=False):
        data = torch.load(path,map_location="cpu",weights_only=True)
        if str(data.get("version","")).startswith("component-"):
            from component_v06 import ComponentPlugin
            if legacy_replay:
                raise ValueError("legacy replay cannot authorize a component bundle")
            if expected is not None:
                for key in ("columns","targets","target_indices","scale","scaler_mean","scaler_scale","checkpoint_hash","H","L"):
                    value=data["h"] if key=="H" else list(data["indices"]) if key=="target_indices" else data["meta"].get(key)
                    if key in expected and expected[key]!=value:
                        raise ValueError("incompatible component input schema: "+key)
            return ComponentPlugin.restore(data)
        cfg=Config(**data["config"]) if "config" in data else legacy_exact(data["seed"])
        if data.get("config_hash",cfg.digest)!=cfg.digest:
            raise ValueError("configuration digest mismatch")
        meta=data["meta"]
        if expected is not None:
            for k in ("columns","targets","target_indices","scale","scaler_mean","scaler_scale","checkpoint_hash","H","L"):
                if k not in expected or expected[k]!=meta.get(k):
                    raise ValueError("incompatible artifact field "+k)
        if "target_indices" in meta and tuple(meta["target_indices"])!=tuple(data["indices"]):
            raise ValueError("incompatible target order")
        obj = cls(data["h"],data["indices"],meta,data["seed"],cfg)
        if "config" not in data:
            data["state"]["block_support"]=obj.block_support
        obj.calibration=data.get("calibration")
        obj.load_state_dict(data["state"])
        deployment=data.get("deployment")
        if deployment and deployment["stage"]!="LEGACY_REPLAY_UNBOUND":
            obj.stage=deployment["stage"]
            if obj.stage not in ("UNFITTED","GEOMETRY_READY_UNSELECTED","SELECTED_ON","SELECTED_OFF"):
                raise ValueError("unknown deployment state")
            obj.selection=deployment["selection"]
            obj.discovery=deployment["discovery"]
            obj.frame_policy=deployment["frame_policy"]
            obj.gate()
        elif legacy_replay:
            obj.stage="LEGACY_REPLAY_UNBOUND"
        else:
            obj.mark_ready(fingerprint([meta.get("files"),meta.get("geometry_version"),"imported_geometry"]))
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
