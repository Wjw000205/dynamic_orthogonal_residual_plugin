"""Half-open target intervals and two distinct inner validation operations."""
import numpy as np


def validate_stage_targets(origins,start,stop,h):
    o=np.asarray(origins)
    if h<1 or stop<=start or o.ndim!=1 or not np.issubdtype(o.dtype,np.integer) or np.any(np.diff(o)<=0):
        raise ValueError("invalid stage, horizon or ordered origins")
    if np.any(o<start) or np.any(o+h>stop):
        raise ValueError("target crosses outer stage")
    return o


def make_origin_blocks(origins,start,stop,h,length):
    o=validate_stage_targets(origins,start,stop,h)
    if length<1:
        raise ValueError("nonpositive block length")
    ids=(o-start)//length
    return [np.flatnonzero(ids==j) for j in np.unique(ids)]


def make_geometry_holdout(origins,start,stop,h,length):
    o=validate_stage_targets(origins,start,stop,h)
    for score in make_origin_blocks(o,start,stop,h,length):
        a=o[score[0]]
        train=np.flatnonzero(o+h<=a)
        purge=np.flatnonzero((o<a)&(o+h>a))
        yield train,purge,score
