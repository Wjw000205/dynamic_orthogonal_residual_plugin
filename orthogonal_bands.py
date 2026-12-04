"""Time-axis subspaces. Construct bases in float64, independently of forecast labels."""
import torch


def cosine_basis(horizon, *, device=None):
    """Columns are orthonormal DCT-II synthesis modes, ordered from DC upwards."""
    if horizon < 1:
        raise ValueError("positive horizon required")
    k = torch.arange(horizon, device=device, dtype=torch.float64)
    q = torch.cos(torch.pi*(k[:,None]+0.5)*k[None,:]/horizon)*(2/horizon)**0.5
    q[:,0] /= 2**0.5
    return q


def low_moments(horizon, cutoff, *, device=None):
    """Partition a strict low DCT band into nested moment directions and a remainder.

    After projecting templates into this band, remove earlier directions twice.
    Skip degenerate templates. Return the untouched higher modes separately.
    """
    if not 1 <= cutoff <= horizon:
        raise ValueError("cutoff outside [1,H]")
    d = cosine_basis(horizon,device=device)
    low = d[:,:cutoff]
    t = torch.linspace(-1,1,horizon,device=device,dtype=d.dtype)
    vectors = []
    groups = {}
    for name,template in (("level",torch.ones_like(t)),("slope",t),("curvature",t.square())):
        v = low.mT@template
        for _ in range(2):
            for prev in vectors:
                v = v-prev*(prev@v)
        norm = v.norm()
        if norm <= 1e-11*max(1.,float(template.norm())):
            continue
        vectors.append(v/norm)
        groups[name] = low@vectors[-1][:,None]
    if len(vectors)<cutoff:
        complete = torch.linalg.qr(torch.stack(vectors,1),mode="complete").Q
        groups["other_low"] = low@complete[:,len(vectors):]
    if cutoff<horizon:
        groups["higher"] = d[:,cutoff:]
    return groups


def orthogonal_band_extension(u,band):
    """Basis for span(band) intersect span(u)^perp. Both arguments have orthonormal columns.

    Use active columns only, without padding. This adds dimensions to the old
    model. It can discard band directions whose projection onto u is nonzero.
    """
    if u.ndim!=2 or band.ndim!=2 or u.size(0)!=band.size(0):
        raise ValueError("expected two time bases [H,r]")
    u,band = u.double(),band.double()
    for q in (u,band):
        if not torch.allclose(q.mT@q,torch.eye(q.size(1),device=q.device,dtype=q.dtype),atol=1e-6,rtol=0):
            raise ValueError("active columns must be orthonormal")
    _,s,vh = torch.linalg.svd(u.mT@band,full_matrices=True)
    rank = int((s>1e-11).sum())
    return band@vh[rank:].mT
