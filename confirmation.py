"""Empirical confirmation of fixed joint frames on externally separated time ranges."""
from dataclasses import asdict,dataclass
import numpy as np
from settings import fingerprint
from analysis_v02 import partition
from native import write

STAGES=("P_fit","S_stop","G_discover","G_confirm","final_test")


@dataclass(frozen=True)
class Policy:
    block_length:int
    min_blocks:int=8
    rule:str="strict_positive_equal_block_mean"
    def __post_init__(self):
        if self.block_length<1 or self.min_blocks<1 or self.rule!="strict_positive_equal_block_mean":
            raise ValueError("unsupported confirmation policy")


def preregister(path,policy,ranges,h):
    if set(ranges)!=set(STAGES) or any(ranges[s][0]>=ranges[s][1] for s in STAGES):
        raise ValueError("missing or invalid time interval")
    if any(ranges[a][1]>ranges[b][0] for a,b in zip(STAGES,STAGES[1:])) or policy.block_length<h:
        raise ValueError("overlap or too-short blocks")
    record=dict(policy=asdict(policy),ranges=ranges,h=h)
    record["id"]=fingerprint(record)
    if path.exists():
        import json
        if json.loads(path.read_text())["id"]!=record["id"]:
            raise ValueError("attempt to replace locked policy")
    else:
        write(path,record)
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
    if len(np.unique(o))!=len(o) or np.any(o<start) or np.any(o+h>stop):
        raise ValueError("target window outside confirmation interval")
    ids,valid=partition(o,start,stop,h,policy.block_length)
    def accepted(g,keep):
        means=[g[keep&(ids==j)].mean() for j in np.unique(ids[keep])]
        return len(means)>=policy.min_blocks and np.mean(means)>0,len(means)
    root,blocks=accepted(parent_gain,valid)
    choices={}
    for j in np.unique(states):
        better,n=accepted(child_gain-(parent_gain if root else 0),valid&(states==j))
        choices[int(j)]=dict(use="child" if better else ("parent" if root else "zero"),blocks=n)
    return dict(status="OK" if blocks>=policy.min_blocks else "INSUFFICIENT_BLOCK_SUPPORT",
                root="parent" if root else "zero",choices=choices,blocks=blocks)

def confirmed_bank(discovered,decision):
    """Publish a whole frame per state. Keep scientific status alongside the fallback bank."""
    frames=np.zeros_like(discovered)
    root=decision.get("root",decision.get("default","parent"))
    if root=="parent":
        frames[:]=discovered[0]
    for j in range(1,len(frames)):
        action=decision.get("choices",{}).get(j,{}).get("use",root)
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
    return dict(status="OK" if min(counts.values())>0 else "BLOCKED_INSUFFICIENT_CALIBRATION",windows=counts)
