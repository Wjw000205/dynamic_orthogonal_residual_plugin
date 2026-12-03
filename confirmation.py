"""Empirical confirmation of fixed joint frames on externally separated time ranges."""
from dataclasses import asdict,dataclass
import numpy as np
from settings import fingerprint
from time_protocol import validate_stage_targets,make_origin_blocks
from native import write

STAGES=("P_fit","S_stop","G_discover","G_confirm","final_test")


@dataclass(frozen=True)
class Policy:
    block_length:int
    min_blocks:int=8
    rule:str="strict_positive_joint_increment"
    risk_weighting:str="origin"
    def __post_init__(self):
        if self.block_length<1 or self.min_blocks<1 or self.rule!="strict_positive_joint_increment" or self.risk_weighting not in ("origin","equal_block"):
            raise ValueError("unsupported confirmation policy")


def preregister(path,policy,ranges,h,upstream_data_usage=None):
    if set(ranges)!=set(STAGES) or any(ranges[s][0]>=ranges[s][1] for s in STAGES):
        raise ValueError("missing or invalid time interval")
    if any(ranges[a][1]>ranges[b][0] for a,b in zip(STAGES,STAGES[1:])) or policy.block_length<h:
        raise ValueError("overlap or too-short blocks")
    record=dict(policy=asdict(policy),ranges=ranges,h=h,upstream_data_usage=upstream_data_usage)
    record["id"]=fingerprint(record)
    import json,os,tempfile
    path.parent.mkdir(exist_ok=True,parents=True)
    with tempfile.NamedTemporaryFile(dir=path.parent,mode="w",encoding="utf8",delete=False) as tmp:
        json.dump(record,tmp,allow_nan=False)
        tmp.flush()
        os.fsync(tmp.fileno())
    try:
        try:
            os.link(tmp.name,path)
        except FileExistsError:
            old=json.loads(path.read_text(encoding="utf8"))
            if old["id"]!=record["id"] or fingerprint({k:v for k,v in old.items() if k!="id"})!=record["id"]:
                raise ValueError("attempt to replace locked policy")
    finally:
        os.unlink(tmp.name)
    return record


def select_frames(locked,origins,states,parent_gain,child_gain):
    """Inputs are post-label gains of frozen frames on G_confirm only; returns whole-frame choices."""
    if not locked:
        return dict(status="BLOCKED_INSUFFICIENT_CALIBRATION",default="parent",choices={})
    if fingerprint({k:v for k,v in locked.items() if k!="id"})!=locked["id"]:
        raise ValueError("confirmation identity mismatch")
    policy=Policy(**locked["policy"])
    h=locked["h"]
    start,stop=locked["ranges"]["G_confirm"]
    o=np.asarray(origins)
    validate_stage_targets(o,start,stop,h)
    independent=check_usage(locked)
    if independent is not None:
        return dict(status="BLOCKED_INSUFFICIENT_CALIBRATION",default="parent",choices={},failure_reason=independent)
    groups=make_origin_blocks(o,start,stop,h,policy.block_length)
    if len(groups)<policy.min_blocks:
        return dict(status="INSUFFICIENT_BLOCK_SUPPORT",default="parent",choices={},blocks=len(groups))
    states=np.asarray(states)
    gp,gc=np.asarray(parent_gain,dtype=float),np.asarray(child_gain,dtype=float)
    if states.dtype.kind not in "iu" or np.any(states<0) or any(v.shape!=o.shape for v in (gp,gc,states)) or not np.isfinite([gp,gc]).all():
        raise ValueError("invalid aligned gain records")
    w=np.full(len(o),1/len(o))
    if policy.risk_weighting=="equal_block":
        for group in groups:
            w[group]=1/(len(groups)*len(group))
    root="parent" if w@gp>0 else "zero"
    base=gp if root=="parent" else np.zeros_like(gp)
    actual=base.copy()
    choices={}
    accepted=0.
    for j in np.unique(states):
        keep=states==j
        blocks=sum(keep[group].any() for group in groups)
        inc=float(w[keep]@(gc[keep]-base[keep]))
        use=j>0 and blocks>=policy.min_blocks and inc>0
        if use:
            actual[keep]=gc[keep]
            accepted+=inc
        choices[str(int(j))]=dict(use="child" if use else root,blocks=int(blocks),windows=int(keep.sum()),increment=inc)
    total=float(w@actual)
    root_gain=float(w@base)
    if abs(total-root_gain-accepted)>1e-10*(1+abs(total)):
        raise AssertionError("policy reconstruction failed")
    return dict(status="OK",root=root,choices=choices,blocks=len(groups),root_gain=root_gain,selected_gain=total,
                relative_to_root=total-root_gain,accepted_increments=accepted,relative_to_zero=total,policy_id=locked["id"])


USAGE=("base_train","base_early_stop","candidate_train","candidate_stop","router_train","router_select","geometry_discovery","scheme_selection","observed_development")


def check_usage(locked):
    usage=locked.get("upstream_data_usage")
    if not isinstance(usage,dict) or any(k not in usage or not isinstance(usage[k],list) for k in USAGE):
        return "missing upstream label-usage manifest"
    for key in USAGE:
        for interval in usage[key]:
            if len(interval)!=2 or interval[1]<=interval[0]:
                raise ValueError("invalid label range "+key)
            for stage in ("G_confirm","final_test"):
                a,b=locked["ranges"][stage]
                if interval[0]<b and interval[1]>a:
                    return f"{key} overlaps {stage}"
    return None


def confirmed_bank(discovered,decision):
    """Publish a whole frame per state. Keep scientific status alongside the fallback bank."""
    frames=np.zeros_like(discovered)
    root=decision.get("root",decision.get("default","parent"))
    if root=="parent":
        frames[:]=discovered[0]
    choices={int(k):item for k,item in decision.get("choices",{}).items()}
    if len(choices)!=len(decision.get("choices",{})) or any(k<0 or k>=len(frames) for k in choices) or root not in ("parent","zero"):
        raise ValueError("frame and confirmation state IDs disagree")
    for j in range(1,len(frames)):
        action=choices.get(j,{}).get("use",root)
        if action=="child":
            frames[j]=discovered[j]
        elif action=="zero":
            frames[j].fill(0)
        elif action!="parent":
            raise ValueError("unknown whole-frame selection")
    return frames,decision["status"]

def audit_stage_origins(locked, origins_by_stage, observed_development=None):
    """Validate a proposed external confirm run before any label-bearing callbacks."""
    if set(origins_by_stage)!=set(STAGES):
        raise ValueError("all five stage indices are required")
    if fingerprint({k:v for k,v in locked.items() if k!="id"})!=locked["id"]:
        raise ValueError("unrecognized policy")
    counts={}
    for stage in STAGES:
        origins=np.asarray(origins_by_stage[stage])
        start,stop=locked["ranges"][stage]
        if origins.ndim!=1 or not np.issubdtype(origins.dtype,np.integer) or np.any(np.diff(origins)<=0):
            raise ValueError("expected strictly ordered integer forecast origins")
        if np.any(origins<start) or np.any(origins+locked["h"]>stop):
            raise ValueError("label window crosses "+stage)
        if stage in ("G_confirm","final_test") and observed_development is not None:
            a,b=observed_development
            if start<b and stop>a:
                raise ValueError("previously observed development interval cannot confirm")
        counts[stage]=len(origins)
    return dict(status="OK" if min(counts.values())>0 and check_usage(locked) is None else "BLOCKED_INSUFFICIENT_CALIBRATION",windows=counts)
