import unittest

import numpy as np

from audit_partition_ceiling import PARTS,best,optimize,totals
from audit_tcn_ceiling import matrices,projectors
from audit_rotation_bound import check_cases


class CeilingTests(unittest.TestCase):
    def test_partitions_include_exact_per_coordinate_max(self):
        self.assertEqual(len(set(PARTS)),128)
        self.assertEqual(sum(len(p)==5 for p in PARTS),35)
        x = np.random.default_rng(3).normal(size=(4,8,5))
        x[:,:,0] = 0.
        scores = totals(x,optimize(x))
        np.testing.assert_allclose(scores[-1],x.max(2).sum(1))
        np.testing.assert_allclose(scores[-1],scores.max(0))
        self.assertTrue(all(len(PARTS[i])==5 for i in best(scores,4)))
        self.assertTrue((best(scores*0)==0).all())

    def test_gain_operator_and_rotation(self):
        rng = np.random.default_rng(178)
        a,p = rng.normal(size=(2,37,4,3))
        d = matrices(a,p)
        whole,two,q = projectors(d).transpose(1,0,2,3)
        for h in (whole,two,q):
            np.testing.assert_allclose(h@h,h,atol=1e-12)
            pred = np.einsum("cij,ncj->nci",h,p)
            gain = (a**2-(a-pred)**2).sum(2).mean(0)/96
            np.testing.assert_allclose(gain,(d*h).sum((1,2)),atol=1e-12)
        val = (d*q).sum((1,2))
        np.testing.assert_allclose(val,np.maximum(np.linalg.eigvalsh(d),0).sum(1),atol=1e-12)
        self.assertTrue((val+1e-12>=(d*two).sum((1,2))).all())
        o = np.linalg.qr(rng.normal(size=(3,3)))[0]
        rotated = projectors(matrices(a@o,p@o))[:,2]
        np.testing.assert_allclose(o@rotated@o.T,q,atol=1e-12)

    def test_multi_action_bounds(self):
        check_cases()


if __name__=="__main__":
    unittest.main()
