"""Synthetic checks of retrospective interventions, with no Weather labels."""
from types import SimpleNamespace
import unittest

import numpy as np
import torch

from audit_split_channels import choose
from audit_split_partitions import ARMS,partition


class SplitAuditTests(unittest.TestCase):
    def setUp(self):
        rng = torch.Generator().manual_seed(123456)
        basis = torch.linalg.qr(torch.randn(4,24,3,generator=rng,dtype=torch.float64)).Q.float()
        self.bank = SimpleNamespace(union=basis,owner=torch.tensor([[0,1,-1],[0,1,1],[0,0,1],[-1,-1,-1]]))

    def test_joint_projector_and_slot_binding(self):
        for arm in ARMS:
            u,owner = (v.cpu() for v in partition(self.bank,arm))
            for i,old in enumerate(self.bank.owner):
                q = self.bank.union[i,:,old>=0]
                v = u[i,:,owner[i]>=0]
                torch.testing.assert_close(q@q.T,v@v.T,atol=2e-7,rtol=0)
                if arm=="rebind" and i==2:
                    self.assertTrue(torch.equal(owner[i],1-old))
                if arm=="rotate" and len(q.T):
                    self.assertFalse(torch.allclose(q[:,0],v[:,0]))
                if arm.startswith("level") and len(q.T):
                    level = 0 if arm=="level_rank" and i==1 else 1
                    a,b = u[i,:,owner[i]==level],u[i,:,owner[i]==1-level]
                    self.assertEqual(a.shape[1],1)
                    self.assertLess(float(b.mean(0).abs().max()),1e-7)
                    torch.testing.assert_close((a@a.T).sum(0),(q@q.T).sum(0),atol=3e-7,rtol=0)

    def test_distinguish_target_and_slot_selection(self):
        v = np.array([[[5.,0.],[1.,0.]],[[0.,0.],[0.,7.]],[[0.,4.],[3.,0.]]])
        table = choose({0:v},2)
        np.testing.assert_array_equal(table[0,0],[[1,1],[1,1]])
        np.testing.assert_array_equal(table[0,1],[[0,0],[1,1]])
        np.testing.assert_array_equal(table[0,2],[[0,1],[0,1]])
        np.testing.assert_array_equal(table[0,3],[[0,2],[2,1]])
        self.assertFalse(table[1].any())


if __name__=="__main__":
    unittest.main()
