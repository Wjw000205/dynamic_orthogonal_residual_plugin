import unittest

import torch

from orthogonal_bands import cosine_basis, low_moments, orthogonal_band_extension
from weather_moment_ridge import frame,predict


class Bands(unittest.TestCase):
    def test_complete_and_moments(self):
        for h,k in [(1,1),(7,2),(96,8),(101,101)]:
            groups = low_moments(h,k)
            q = torch.cat(list(groups.values()),1)
            torch.testing.assert_close(q.T@q,torch.eye(h,dtype=q.dtype),atol=1e-11,rtol=0)
            t = torch.linspace(-1.,1.,h,dtype=q.dtype)
            for j in range(min(3,k)):
                torch.testing.assert_close(q[:,j+1:k].T@t.pow(j),q.new_zeros(k-j-1),atol=1e-10,rtol=0)
            d = cosine_basis(h)
            torch.testing.assert_close(q[:,:k]@q[:,:k].T,d[:,:k]@d[:,:k].T,atol=1e-11,rtol=0)

    def test_intersection_preserves_band_and_existing_union(self):
        d = cosine_basis(96)
        u = torch.stack([(d[:,0]+d[:,8])/2**.5,d[:,1]],1)
        band = d[:,8:]
        v = orthogonal_band_extension(u,band)
        self.assertEqual(v.size(1),87)
        torch.testing.assert_close(u.T@v,v.new_zeros(2,87),atol=1e-12,rtol=0)
        torch.testing.assert_close(band@band.T@v,v,atol=1e-12,rtol=0)
        torch.testing.assert_close(v.T@v,torch.eye(87,dtype=v.dtype),atol=1e-12,rtol=0)

    def test_inference_orthogonality_and_disable(self):
        torch.manual_seed(121)
        labels = list(map(str,range(21)))
        groups = frame("cpu")
        m = dict(version="weather-moment-ridge-1",basis=groups,channels=labels,
                 center=0.,scale=1.,weights=torch.randn(21,432,96,dtype=torch.double)/432,
                 bias=0.,enabled={k:torch.ones(21,dtype=torch.bool) for k in groups})
        x,b = torch.randn(3,336,21),torch.randn(3,96,21)
        out = predict(m,x,b,labels,labels,True,include_high=False)
        components = list(out["components"].values())
        torch.testing.assert_close(out["prediction"],b+sum(components))
        for i,a in enumerate(components):
            for v in components[:i]:
                self.assertLess(float((a*v).sum(1).abs().max()),1e-12)
        self.assertFalse(out["enabled"]["high8_15"].any())
        self.assertEqual(int(components[-1].count_nonzero()),0)
        with self.assertRaises(ValueError):
            predict(m,x,b,labels[::-1],labels)


if __name__=="__main__":
    unittest.main()
