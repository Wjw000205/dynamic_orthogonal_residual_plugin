import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from soft_ceiling import (BINS,best_scale,cert_for,controls,fixed_soft,run,verify_soft)


class SoftCeilingTests(unittest.TestCase):
    def test_exact_scale_and_common_group(self):
        d=np.array([-2.,0.,4.,1.,1.])
        v=np.array([1.,1.,1.,2.,0.])
        gain,alpha=best_scale(d,v)
        np.testing.assert_allclose(alpha,[0,.5,1,.75,1])
        np.testing.assert_allclose(gain,[0,.25,4,1.125,1])
        # Two equal-power directions have distinct optima. One common scale loses.
        d=np.array([[0.,0.],[-1.,1.]])
        v=np.array([[0.,0.],[1.,1.]])
        self.assertAlmostEqual(fixed_soft(d,v,[0,2]),.5)
        self.assertAlmostEqual(fixed_soft(d,v,[0,1,2]),1.)

    def test_quadratic_curve_is_exact_between_controls(self):
        rng=np.random.default_rng(8107)
        sym=lambda x:x+x.swapaxes(-1,-2)
        d=sym(rng.normal(size=(7,8,8)))
        x=rng.normal(size=d.shape)
        v=x@x.swapaxes(-1,-2)
        values=controls(d,v)
        for k in range(BINS):
            t=rng.uniform()
            a=(k+t)/BINS
            y=values[:,2*k:2*k+3]
            exact=(1-t)**2*y[:,0]+2*t*(1-t)*y[:,1]+t*t*y[:,2]
            np.testing.assert_allclose(exact,a*d+a*(1-a)*v,atol=1e-13,rtol=1e-13)

    def test_rotated_analytic_case_and_forged_bounds(self):
        rng=np.random.default_rng(937)
        q=np.linalg.qr(rng.normal(size=(8,8)))[0]
        # Shared eigenbasis gives an exact optimum by independent scalar selection.
        # A rotation cannot improve it, because each projected gain is a weighted
        # average of its gains on these axes, with doubly stochastic weights.
        diag=rng.normal(size=(7,8))
        power=rng.uniform(.5,2.,size=(7,8))
        diag[0]=power[0]=0.
        d=(q*diag[:,None,:])@q.T
        v=(q*power[:,None,:])@q.T
        expected=best_scale(diag,power)[0].max(0).sum()
        with threadpool_limits(1):
            cert=cert_for(d,v)
        args=[cert["soft_"+k] for k in ("q","actions","alpha","bound")]
        bounds=verify_soft(d,v,*args)
        self.assertGreaterEqual(bounds["upper"],expected-1e-12)
        self.assertLessEqual(bounds["lower"],expected+1e-12)
        self.assertLess(bounds["upper"]-expected,.02)
        with self.assertRaises(ValueError):
            verify_soft(d,v,args[0],args[1],np.full(8,1.01),args[3])
        # A zero envelope covers the interval endpoints here, but misses a=0.5.
        with self.assertRaises(ArithmeticError):
            verify_soft(0*d,v,args[0],args[1],args[2],np.zeros((8,8)))

    def test_archive_readback(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            fold=root/"2000-01"
            fold.mkdir()
            low=np.zeros((21,7,8,8))
            high=np.zeros((21,7,88))
            power=np.zeros_like(low)
            high_power=np.zeros_like(high)
            power[:,1,0,0]=1.
            high_power[0,2,0]=2.
            labels=["rain (mm)"]+[str(i) for i in range(20)]
            np.savez(fold/"evaluation_1.npz",low=low,high=high,power_low=power,power_high=high_power,
                     n=20,channels=labels,base=np.ones(21))
            run(root)
            run(root,check=True)
            summary=pd.read_csv(root/"ceiling_summary.csv").set_index(["scope","pool"])
            self.assertAlmostEqual(summary.loc[("all","hard"),"lower"],0.)
            self.assertAlmostEqual(summary.loc[("all","soft"),"lower"],.25+.5/21)
            self.assertAlmostEqual(summary.loc[("no_rain","soft"),"lower"],.25)


if __name__=="__main__":
    unittest.main()
