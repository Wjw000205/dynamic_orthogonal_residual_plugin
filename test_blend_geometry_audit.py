"""Analytic checks on the retrospective risk audit. No study data are used."""
import itertools
import unittest

import numpy as np
from scipy.optimize import minimize

from audit_blend_geometry import triangle,value,static_optimum


class RiskAudit(unittest.TestCase):
    def test_triangle_matches_constrained_fit(self):
        rng=np.random.default_rng(231)
        n=100
        for live in [np.zeros(n),np.full(n,.4),rng.random(n)]:
            for _ in range(18):
                p=rng.normal(size=n)
                y=rng.normal(size=n)+rng.uniform(-.5,1.5)*p+rng.uniform(-.7,1.4)*live*p
                m=np.array([np.mean(y*p),np.mean(y*p*live),np.mean(p*p),
                            np.mean(p*p*live),np.mean((p*live)**2)])
                fit=minimize(lambda x:-value(m,*x),[.25,.25],method="SLSQP",bounds=[(0.,1.)]*2,
                             constraints=[dict(type="ineq",fun=lambda x:1-x.sum())],tol=1e-12)
                self.assertTrue(fit.success)
                self.assertAlmostEqual(float(triangle(m)),-fit.fun,places=9)
        self.assertEqual(float(triangle(np.zeros(5))),0.)

    def test_same_k_optimum_matches_enumeration(self):
        rng=np.random.default_rng(93)
        c=rng.normal(size=(7,96))
        v=rng.uniform(.1,1.5,size=c.shape)
        def gain(a,b):
            x,z=c[:,a:b].sum(1),v[:,a:b].sum(1)
            scale=np.clip(x/z,0,1)
            return np.max(scale*(2*x-z*scale))
        groups=[dict(cols=list(range(a,b))) for a,b in [(0,4),(4,78),(78,96)]]
        out=static_optimum(c,v,groups)
        best=max(gain(0,a)+gain(a,b)+gain(b,96) for a,b in itertools.combinations(range(1,96),2))
        self.assertAlmostEqual(best,out["static_same_K"],places=10)
        self.assertGreaterEqual(out["static_same_K"],out["static_current"]-1e-12)
        self.assertGreaterEqual(out["static_single"],out["static_same_K"]-1e-12)


if __name__=="__main__":
    unittest.main()
