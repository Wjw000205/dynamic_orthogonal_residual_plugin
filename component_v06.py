"""Versioned component predictor on a frozen union of temporal directions."""
import copy
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from torch import nn
from plugin import Candidates, Plugin, project_candidates, query
from inference_v04 import PreparedPlugin
from settings import Config, fingerprint


LEGACY_COMPONENTS="component-v06.1"
COORDINATE_READOUT="component-coordinate-v1"
PRIVATE_READOUT="component-private-coordinate-v1"
WIDE_READOUT="component-wide-coordinate-v1"
FIXED_READOUTS=(PRIVATE_READOUT,WIDE_READOUT)


@dataclass(frozen=True)
class ComponentSpec:
    max_components: int
    rank_budget: int
    dictionary_dim: int
    version: str = "component-v06.1"

    def __post_init__(self):
        if self.version not in (LEGACY_COMPONENTS,COORDINATE_READOUT,*FIXED_READOUTS) or any(type(x)!=int or x<1 for x in
                (self.max_components,self.rank_budget,self.dictionary_dim)):
            raise ValueError("invalid component specification")


@dataclass(frozen=True)
class FixedReadoutSpec(ComponentSpec):
    active_slots: tuple = ()
    hidden_width: int = 64

    def __post_init__(self):
        super().__post_init__()
        if self.version not in FIXED_READOUTS or type(self.hidden_width) is not int or self.hidden_width < 1:
            raise ValueError("invalid fixed readout specification")
        if tuple(sorted(set(self.active_slots))) != tuple(self.active_slots) or any(
                type(k) is not int or not 0 <= k < self.max_components for k in self.active_slots):
            raise ValueError("invalid active slot bank")


def balanced(rank, cap):
    k=min(rank,cap)
    return [slot for slot in range(k) for _ in range(rank//k+(slot<rank%k))]


def atomic_save(path,payload):
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent,prefix=path.name,suffix=".tmp",delete=False) as f:
        tmp=Path(f.name)
    try:
        torch.save(payload,tmp)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


class ConditionalReadout(nn.Module):
    def __init__(self,coordinate_horizon=None,hidden_width=64):
        super().__init__()
        if coordinate_horizon is not None:
            if not 1<=coordinate_horizon<=64:
                raise ValueError("complete coordinate readout requires 1 <= H <= 64")
            self.register_buffer("time_coordinates",torch.eye(coordinate_horizon))
        width=hidden_width
        self.features=nn.Sequential(nn.Linear(100,width),nn.GELU(),nn.Linear(width,64))
        self.temporal=nn.Sequential(nn.Conv1d(67,width,3,padding=1),nn.GELU(),
                                    nn.Conv1d(width,width,3,padding=1),nn.GELU())
        self.embedding=nn.Linear(2*width,64)
        self.readout=nn.Sequential(nn.Linear(160,width),nn.GELU(),nn.Linear(width,64))
        nn.init.zeros_(self.readout[-1].weight)
        nn.init.zeros_(self.readout[-1].bias)

    def forward(self,z,ctx,pos,q,mask):
        n,k,h,r=q.shape
        c=z.shape[2]
        coeff_z=q.transpose(-1,-2)@z.reshape(n,1,h,c*64)
        tz=(q@coeff_z).reshape(n,k,h,c,64)
        leverage=q.square().sum(-1)
        ranks=mask.sum(-1)
        scalars=torch.stack((leverage,ranks[:,:,None].expand(-1,-1,h)/h,pos[:,None].expand(-1,k,-1)),-1)
        inputs=torch.cat((tz,scalars[:,:,:,None].expand(-1,-1,-1,c,-1)),-1)
        hidden=self.temporal(inputs.permute(0,1,3,4,2).reshape(n*k*c,67,h))
        pooled=torch.cat((hidden.mean(-1),(hidden.square().mean(-1)+1e-8).sqrt()),-1)
        e=self.embedding(pooled).reshape(n,k,c,64)
        w=self.readout(torch.cat((e,ctx[:,None].expand(-1,k,-1,-1)),-1))
        read_basis=z
        coords=getattr(self,"time_coordinates",None)
        if coords is not None:
            # The descriptor still sees all learned features; only the final synthesis map changes.
            fixed=coords[None,:,None,:].expand(n,-1,c,-1)
            read_basis=torch.cat((fixed,z[...,h:]),dim=-1)
            coeff_z=q.transpose(-1,-2)@read_basis.reshape(n,1,h,c*64)
        m=torch.einsum("nhcd,nkcd->nkhc",read_basis,w)
        return m,coeff_z.reshape(n,k,r,c,64)


class ComponentPlugin(Plugin):
    def __init__(self,h,indices,meta,cfg,spec,ranks):
        nn.Module.__init__(self)
        self.spec,self.cfg,self.ranks=spec,cfg,tuple(ranks)
        self.h,self.seed,self.indices,self.meta=h,cfg.seed,tuple(indices),copy.deepcopy(meta)
        if len(set(indices))!=len(indices) or len(set(meta["columns"]))!=len(meta["columns"]):
            raise ValueError("expected distinct target and channel identities")
        if tuple(meta.get("target_indices",indices))!=self.indices or meta.get("H",h)!=h:
            raise ValueError("source target order or horizon mismatch")
        if cfg.hidden_dim!=32 or len(ranks)!=cfg.prototypes+1 or not self.indices or min(indices)<0 or max(indices)>=len(meta["columns"]):
            raise ValueError("incompatible encoder or input schema")
        if any(r<0 or r>min(spec.rank_budget,spec.dictionary_dim,h) for r in ranks):
            raise ValueError("union exceeds temporal rank budget")
        self.experts=Candidates(cfg,len(meta["columns"]))
        del self.experts.heads
        self.experts.eval().requires_grad_(False)
        if spec.version in FIXED_READOUTS:
            if not isinstance(spec,FixedReadoutSpec):
                raise ValueError("fixed readouts require an explicit bank specification")
            if spec.version==PRIVATE_READOUT:
                self.predictor=nn.ModuleDict({str(k):ConditionalReadout(h,spec.hidden_width) for k in spec.active_slots})
            else:
                self.predictor=ConditionalReadout(h,spec.hidden_width)
        else:
            self.predictor=ConditionalReadout(h if spec.version==COORDINATE_READOUT else None)
        self.rotations=nn.ParameterList([nn.Parameter(torch.zeros(r,r)) for r in ranks])
        if spec.version in FIXED_READOUTS:
            self.rotations.requires_grad_(False)
        width=max(1,max(ranks))
        self.register_buffer("union",torch.zeros(len(ranks),h,width))
        self.register_buffer("owner",torch.full((len(ranks),width),-1,dtype=torch.long))
        for name,v in dict(mean=torch.zeros(20),std=torch.ones(20),centers=torch.zeros(cfg.prototypes,20),
                nproto=torch.tensor(0),cutoff=torch.tensor(0.),support=torch.zeros(len(ranks),dtype=torch.long),
                block_support=torch.zeros(len(ranks),dtype=torch.long),enabled=torch.tensor(False)).items():
            self.register_buffer(name,v)
        self.stage="UNFITTED"
        self.calibration=self.selection=self.discovery=None
        self.frame_policy="routed"

    @property
    def q(self):
        return self.union

    @classmethod
    def from_legacy(cls,p,cap,max_components=8,*,version=LEGACY_COMPONENTS,hidden_width=64):
        if not 1<=cap<=max_components: raise ValueError("invalid group cap")
        frames=[];columns=[]
        for q,m in zip(p.q,p.mask):
            keys=m.nonzero().tolist()
            columns.append(keys)
            frames.append(torch.stack([q[k,:,t] for k,t in keys],1) if keys else q.new_empty(p.h,0))
        meta={k:copy.deepcopy(p.meta[k]) for k in ("columns","targets","target_indices","scale","checkpoint_hash","L","H","splits","scaler_mean","scaler_scale") if k in p.meta}
        meta.update(source_columns=columns,source_dependency=p.dependency_id(),source_selection=p.selection["id"])
        spec=ComponentSpec(max_components,p.cfg.rank_cap,p.h if p.h<=p.cfg.full_horizon else min(p.cfg.dct_dim,p.h),version=version)
        if version in FIXED_READOUTS:
            slots=tuple(range(min(cap,max(v.shape[1] for v in frames))))
            spec=FixedReadoutSpec(**asdict(spec),active_slots=slots,hidden_width=hidden_width)
        elif hidden_width!=64:
            raise ValueError("legacy versions use hidden width 64")
        obj=cls(p.h,p.indices,meta,p.cfg,spec,[v.shape[1] for v in frames]).to(p.q.device)
        st=p.experts.state_dict()
        obj.experts.load_state_dict({k:st[k] for k in obj.experts.state_dict()},strict=True)
        for name in ("mean","std","centers","nproto","cutoff","support","block_support"):
            getattr(obj,name).copy_(getattr(p,name))
        for j,u in enumerate(frames):
            r=u.shape[1]
            obj.union[j,:,:r]=u
            obj.owner[j,:r]=torch.tensor(balanced(r,cap),device=u.device,dtype=torch.long)
        obj.frame_policy=p.frame_policy
        obj.mark_ready(fingerprint([p.discovery,p.dependency_id(),"frozen_union"]))
        obj.validate()
        return obj.eval()

    def validate(self):
        if self.spec.version in FIXED_READOUTS:
            occupied=tuple(torch.unique(self.owner[self.owner>=0],sorted=True).tolist())
            if occupied!=tuple(self.spec.active_slots) or any(a.any() for a in self.rotations):
                raise ValueError("fixed readout bank or rotations changed")
        for net in self._readouts():
            coords=getattr(net,"time_coordinates",None)
            if self.spec.version!=LEGACY_COMPONENTS:
                if coords is None or not torch.equal(coords,torch.eye(self.h,device=self.union.device,dtype=self.union.dtype)):
                    raise ValueError("invalid coordinate readout basis")
            elif coords is not None:
                raise ValueError("unexpected coordinate basis on legacy readout")
        if self.frame_policy not in ("global","routed"): raise ValueError("frame policy")
        for j,r in enumerate(self.ranks):
            u=self.union[j,:,:r]
            a=self.owner[j,:r]
            if (a<0).any() or (a>=self.spec.max_components).any() or (self.owner[j,r:]!=-1).any() or self.union[j,:,r:].any():
                raise ValueError("invalid direction ownership or padding")
            torch.testing.assert_close(u.T@u,torch.eye(r,device=u.device,dtype=u.dtype),atol=3e-5,rtol=2e-5)

    def select(self,*args,**kwargs):
        self.validate()
        return super().select(*args,**kwargs)

    def _readouts(self):
        if self.spec.version==PRIVATE_READOUT:
            if type(self.predictor) is not nn.ModuleDict or tuple(self.predictor)!=tuple(map(str,self.spec.active_slots)):
                raise ValueError("private bank schema mismatch")
            return list(self.predictor.values())
        return [self.predictor]

    def check_architecture(self):
        nets=self._readouts()
        if self.spec.version==PRIVATE_READOUT:
            storage=[v.untyped_storage().data_ptr() for net in nets for v in net.parameters()]
            if len(storage)!=len(set(storage)):
                raise ValueError("private parameter storage is aliased")
        for net in nets:
            self._check_readout(net,getattr(self.spec,"hidden_width",64))

    def _check_readout(self,net,width):
        if type(net) is not ConditionalReadout or self.experts.cfg!=self.cfg:
            raise ValueError("unregistered component architecture")
        for layers,expected in [(net.features,(100,width,64)),(net.readout,(160,width,64))]:
            if len(layers)!=3 or type(layers[1]) is not nn.GELU or layers[1].approximate!="none":
                raise ValueError("component activation differs from schema")
            for layer,cin,cout in zip((layers[0],layers[2]),expected,expected[1:]):
                if type(layer) is not nn.Linear or (layer.in_features,layer.out_features)!=(cin,cout):
                    raise ValueError("component affine map differs from schema")
        if len(net.temporal)!=4 or type(net.embedding) is not nn.Linear or (net.embedding.in_features,net.embedding.out_features)!=(2*width,64):
            raise ValueError("component encoder differs from schema")
        for i,cin in ((0,67),(2,width)):
            conv,act=net.temporal[i],net.temporal[i+1]
            if (type(conv) is not nn.Conv1d or type(act) is not nn.GELU or act.approximate!="none"
                or (conv.in_channels,conv.out_channels,conv.groups)!=(cin,width,1) or conv.kernel_size!=(3,)
                or conv.padding!=(1,) or conv.stride!=(1,) or conv.dilation!=(1,) or conv.padding_mode!="zeros"):
                raise ValueError("component temporal encoder differs from schema")

    def gate(self):
        if self.stage=="LEGACY_REPLAY_UNBOUND":
            raise ValueError("component models require bound selection")
        return super().gate()

    def dependency_id(self):
        self.check_architecture()
        return fingerprint([super().dependency_id(),asdict(self.spec),self.ranks,self.meta,"shared-conv67x64-v1"])

    def train(self,mode=True):
        super().train(mode)
        self.experts.eval()
        return self

    def encode(self,x,b):
        with torch.no_grad():
            views=self.experts.encode_views(x,self.indices,(0,1,2))
            ctx=torch.cat([views[k] for k in range(3)],-1)
            queries=query(x,b,self.indices)
            j,dist,ood=self.route(x,b)
            low=self.support[j]<self.cfg.min_support
            state=j.masked_fill(ood|low,0)
            if self.frame_policy=="global": state=torch.zeros_like(state)
        return ctx,queries,state,ood,low,dist

    def rotated(self):
        if self.spec.version in FIXED_READOUTS:
            return self.union
        mats=[]
        for j,(r,a) in enumerate(zip(self.ranks,self.rotations)):
            u=self.union[j,:,:r]
            if r:
                eye=torch.eye(r,device=u.device,dtype=u.dtype)
                skew=a-a.T
                u=u@torch.linalg.solve(eye-skew,eye+skew)
            mats.append(nn.functional.pad(u,(0,self.union.shape[-1]-r)))
        return torch.stack(mats)

    def compute(self,ctx,queries,state,slots=None):
        # Only globally occupied slots are evaluated; public tensors retain K_max slots.
        if slots is None: slots=torch.unique(self.owner[self.owner>=0],sorted=True)
        n,h,c=queries.shape[:3]
        inputs=torch.cat((ctx[:,None].expand(-1,h,-1,-1),queries),-1)
        mask=self.owner[state,None,:]==slots[None,:,None]
        q=self.rotated()[state,None]*mask[:,:,None,:]
        if len(slots):
            if self.spec.version==PRIVATE_READOUT:
                candidates=[]
                descriptors=[]
                for i,k in enumerate(slots.tolist()):
                    net=self.predictor[str(k)]
                    candidate,descriptor=net(net.features(inputs),ctx,queries[:,:,0,3],q[:,i:i+1],mask[:,i:i+1])
                    candidates.append(candidate)
                    descriptors.append(descriptor)
                m,cz=torch.cat(candidates,1),torch.cat(descriptors,1)
            else:
                m,cz=self.predictor(self.predictor.features(inputs),ctx,queries[:,:,0,3],q,mask)
            coef,v=project_candidates(q,m)
        else:
            m=v=ctx.new_empty(n,0,h,c)
            coef=ctx.new_empty(n,0,q.shape[-1],c)
            cz=ctx.new_empty(n,0,q.shape[-1],c,64)
        return slots,q,mask,m,coef,v,cz

    def _predict(self,gate,x,base_pred,x_time=None,future_time=None,known_future_cov=None,target_indices=None,
                 x_mask=None,return_aux=True,channel_ids=None):
        x,b=self._canonical_inputs(x,base_pred,target_indices,x_mask,channel_ids)
        if not return_aux and not gate: return b
        ctx,query_values,j,ood,low,dist=self.encode(x,b)
        slots,q,mask,m,a,v,cz=self.compute(ctx,query_values,j)
        raw=b+v.sum(1)
        pred=raw if gate else b
        if not return_aux: return pred
        def pad(t):
            return t.new_zeros(len(t),self.spec.max_components,*t.shape[2:]).index_copy(1,slots,t)
        q,mask,m,a,v=map(pad,(q,mask,m,a,v))
        ranks=mask.sum(-1)
        count=(ranks>0).sum(1)
        reason=torch.where(ood,1,torch.where(low,2,torch.where(count==0,3,0)))
        return dict(prediction=pred,base_prediction=b,raw_prediction=raw,candidate_predictions=m,
                    components=v*gate,raw_components=v,coefficients=a*gate,raw_coefficients=a,
                    component_mask=(ranks>0)&gate,component_ranks=ranks*gate,basis_mask=mask&gate,
                    raw_component_ranks=ranks,raw_basis_mask=mask,raw_geometry_columns=q,geometry_columns=q*gate,
                    raw_K=count,executed_K=count*gate,raw_R=ranks.sum(1),executed_R=ranks.sum(1)*gate,
                    state_id=j,fallback_reason=reason,routing_distance=dist,trigger_ood=ood,trigger_low_support=low,
                    gate_enabled=gate,selection_id=(self.selection or {}).get("id"),channel_identity_mapping=self.meta["columns"])

    def prepare_inference(self):
        return PreparedComponents(self)

    def bundle(self):
        return dict(version=self.spec.version,spec=asdict(self.spec),config=asdict(self.cfg),h=self.h,
                    indices=self.indices,meta=self.meta,ranks=self.ranks,state=self.state_dict(),stage=self.stage,
                    discovery=self.discovery,selection=self.selection,frame_policy=self.frame_policy,dependency=self.dependency_id())

    @classmethod
    def restore(cls,data):
        if data["version"]!=data["spec"]["version"]: raise ValueError("inconsistent component schema")
        spec_type=FixedReadoutSpec if data["version"] in FIXED_READOUTS else ComponentSpec
        obj=cls(data["h"],data["indices"],data["meta"],Config(**data["config"]),spec_type(**data["spec"]),data["ranks"])
        obj.load_state_dict(data["state"],strict=True)
        obj.stage,obj.discovery,obj.selection,obj.frame_policy=(data[k] for k in ("stage","discovery","selection","frame_policy"))
        if obj.stage not in ("GEOMETRY_READY_UNSELECTED","SELECTED_ON","SELECTED_OFF") or obj.dependency_id()!=data["dependency"]:
            raise ValueError("bundle identity mismatch")
        obj.validate()
        obj.gate()
        return obj.eval()

    def save(self,path):
        self.gate()
        atomic_save(path,self.bundle())

    @classmethod
    def load(cls,path):
        return cls.restore(torch.load(path,map_location="cpu",weights_only=True))


class PreparedComponents(PreparedPlugin):
    @staticmethod
    def _semantics(p):
        if p.stage not in ("SELECTED_ON","SELECTED_OFF") or any(m.training for m in p.modules()):
            raise ValueError("selected eval component model required")
        if any(v.device!=p.q.device or (v.is_floating_point() and v.dtype!=torch.float32) for v in p.state_dict().values()):
            raise ValueError("single-device FP32 required")
        p.validate()
        return dict(format=p.spec.version,selection=p.selection["id"],dependency=p.dependency_id(),
                    inference_format_version=2,device=str(p.q.device),dtype="float32",eval=True)
