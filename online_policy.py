"""Causal low-band calibration. Time is measured in integer ten-minute ticks."""
import numpy as np

H = 96
HALF_LIFE = 288
PRIOR = {"family": (4., 1.), "pooled": (2., 2.), "slow": (4., 4.), "fast": (1., 1.)}
CONFIG = dict(horizon=H, half_life=HALF_LIFE, ridge_neural={k:list(v) for k,v in PRIOR.items()},
              min_power=1e-18, low_rank=8, reset="calendar_month")


def strengths(prior, action, cross, power, mass, mode):
    """Blend monthly prior with bounded least squares, separately per selected group.

    cross and power are discounted inner products and energies of raw predictions.
    Mass counts horizon-equivalents, not independent observations.
    """
    if mode not in PRIOR:
        raise ValueError("Unknown calibration mode")
    a, j, c, v, n = np.broadcast_arrays(prior, action, cross, power, mass)
    if (not all(np.isfinite(x).all() for x in (a,j,c,v,n)) or np.any((a<0)|(a>1)) or
            np.any((j<0)|(j>6)|(j!=np.floor(j))) or np.any(v<0) or np.any(n<0)):
        raise ValueError("Invalid calibration inputs")
    ridge, neural = PRIOR[mode]
    trust = np.where(j<=4, ridge, neural)
    live = np.clip(np.divide(c,v,out=np.zeros_like(c,dtype=float),where=v>CONFIG["min_power"]),0.,1.)
    w = np.where(v>CONFIG["min_power"],n/(n+trust),0.)
    return np.where(j==0,0.,np.clip(a+w*(live-a),0.,1.))


def group_sum(values, owner):
    """Repeat each sum on its member columns. The last axis contains low columns."""
    labels = np.asarray(owner)
    return np.einsum("...i,...ij->...j",values,labels[..., :, None]==labels[..., None, :])


def settled(ticks, values):
    """Vectorized delayed streaming sum for one month, including irregular gaps.

    The inclusive prefix endpoint is the last issued forecast whose entire target
    is already known before the first predicted tick. No filtering across that endpoint.
    """
    t = np.asarray(ticks)
    x = np.asarray(values,dtype=np.float64)
    if (t.ndim!=1 or not len(t) or not np.issubdtype(t.dtype,np.integer)
            or np.any(np.diff(t)<=0) or t[-1]-t[0]>31*144 or len(t)!=len(x)):
        raise ValueError("Expected one ordered forecast month")
    end = np.searchsorted(t+H,t,side="right")
    weight = np.exp2((t-t[0])/HALF_LIFE)
    scale = np.exp2(H/HALF_LIFE)/(H*weight)
    shape = (len(t),)+(1,)*(x.ndim-1)
    sums = np.cumsum(x*weight.reshape(shape),axis=0)
    sums = sums[np.maximum(end-1,0)]
    sums[end==0] = 0.
    return sums*scale.reshape(shape)
