import unittest
import numpy as np
import torch

from soft_policy import FIELDS,history,optimum,plans,pool,refine,statistics,support


def evidence():
    d={k:np.zeros((5,1,7,*shape)) for k,shape in zip(FIELDS,[(8,8),(88,),(8,8),(88,)])}
    d["support"]=np.array([5,5,5,5,10])
    return d


class SoftTests(unittest.TestCase):
    def test_support_and_history(self):
        self.assertEqual(support([]),0)
        self.assertEqual(support(np.arange(409)),5)
        self.assertEqual(support([0,15,95,96,192,500]),4)
        older,newer=evidence(),evidence()
        newer["low"][:]=2.
        older["low"][:]=1.
        newer["low"][4]=1e6  # legacy selection is excluded
        prior,n=history([newer,older])
        self.assertEqual(n,5)
        np.testing.assert_allclose(prior["low"],2.7/1.7)
        older["support"][:]=0
        np.testing.assert_allclose(pool(older,0,4,prior,n)["low"],prior["low"][0])
        self.assertEqual(history([older]),(None,0.))

    def test_shrink_matches_direct_squared_risk(self):
        torch.manual_seed(874)
        a=torch.randn(25,1,96,dtype=torch.float64)
        p=torch.randn(25,1,7,96,dtype=torch.float64)
        p[:,:,0]=0
        p[:,:,1]=a*2
        d,h,v,w=statistics(a,p)
        for gain,power in [(d[0,1].trace(),v[0,1].trace()),(h[0,1].sum(),w[0,1].sum())]:
            scale,score=optimum(gain.numpy(),power.numpy())
            self.assertAlmostEqual(float(scale),.5)
            self.assertAlmostEqual(float(score),float(power)/4)
        scale,_=optimum(np.array([-5.,4.,0.]),np.array([1.,1.,0.]))
        np.testing.assert_array_equal(scale,[0,1,0])

    def test_matching_and_temporal_isolation(self):
        d=evidence()
        # Expert 1 overshoots by a factor of two, expert 2 has weaker full-strength gain.
        d["power_high"][:,:,1,0]=4.
        d["high"][:,:,2,0]=.25
        d["power_high"][:,:,2,0]=.25
        p=plans(d,[d])["soft"][0]
        g=next(x for x in p["groups"] if 8 in x["cols"])
        self.assertEqual(g["action"],1)
        self.assertAlmostEqual(g["alpha"],.5)
        d["high"][3,:,1,0]=-20.
        changed=plans(d,[])["soft"][0]
        other=next(x for x in changed["groups"] if 8 in x["cols"])
        self.assertEqual(other["action"],1)
        self.assertEqual(other["alpha"],0.)
        self.assertFalse(other["enabled"])

    def test_empty_period_uses_only_preceding_folds(self):
        d=evidence()
        d["power_high"][:,:,1,0]=4.
        result=plans(d,[d])
        self.assertTrue(any(g["enabled"] for g in result["empty_soft"][0]["groups"]))
        for name in ("empty_dynamic","empty_soft_local"):
            self.assertFalse(any(g["enabled"] for g in result[name][0]["groups"]))


if __name__=="__main__":
    unittest.main()
