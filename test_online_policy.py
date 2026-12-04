"""Prefix causality, exact event ordering and low-group invariance (FP64, seed 731)."""
import unittest

import numpy as np

from online_policy import settled, group_sum, strengths, HALF_LIFE, H


class OnlinePolicyTest(unittest.TestCase):
    def test_delayed_irregular_prefix(self):
        ticks=np.array([0,1,3,95,96,97,120,900,1000])
        x=np.arange(18.).reshape(-1,2)
        got=settled(ticks,x)
        for i,t in enumerate(ticks):
            ok=ticks+H<=t
            w=np.exp2(-(t-ticks[ok]-H)/HALF_LIFE)/H
            np.testing.assert_allclose(got[i],w@x[ok],atol=1e-14)
            altered=x.copy()
            altered[~ok]=1e12
            np.testing.assert_array_equal(settled(ticks,altered)[i],got[i])
        np.testing.assert_array_equal(got[3],[0,0])
        np.testing.assert_allclose(got[4],x[0]/H)
        with self.assertRaises(ValueError):
            settled([10,10],[1,1])

    def test_family_and_zero_evidence(self):
        a=np.array([.3,.3,.3,.3,0])
        j=np.array([1,6,4,5,0])
        x=strengths(a,j,[2,2,-3,0,1],[1,1,1,0,1],1,"family")
        np.testing.assert_allclose(x,[.44,.65,.24,.3,0],atol=1e-14)
        np.testing.assert_array_equal(strengths(a,j,1,1,0,"family"),a)
        np.testing.assert_allclose(strengths(a[:2],j[:2],1,1,1,"pooled"),[.3+.7/3]*2)

    def test_rotation_preserves_group_strength(self):
        rng=np.random.default_rng(731)
        owner=np.array([[0,0,0,2,2,3,4,4]])
        p,y=rng.normal(size=(2,11,1,8))
        q=np.eye(8)
        for k in np.unique(owner):
            ix=np.flatnonzero(owner[0]==k)
            q[np.ix_(ix,ix)]=np.linalg.qr(rng.normal(size=(len(ix),len(ix))))[0]
        def stats(x,z):
            return group_sum(x*z,owner),group_sum(x*x,owner)
        np.testing.assert_allclose(stats(p,y),stats(p@q,y@q),atol=1e-13)


if __name__=="__main__":
    unittest.main()
