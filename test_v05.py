import copy
import unittest

import torch
from torch import nn

from adapt_v05 import objective, step_active


class AdaptationTests(unittest.TestCase):
    def test_matched_mask_and_denominator(self):
        # Two targets and distinct temporal axes expose accidental channel projections.
        m=torch.arange(24,dtype=torch.float64).reshape(2,3,2,2).requires_grad_()
        r=torch.ones(2,2,2,dtype=m.dtype)
        q=torch.zeros(2,3,2,1,dtype=m.dtype)
        q[0,0,1,0]=1
        q[1,2,0,0]=1
        active=q.flatten(2).any(2)
        full=objective("FULL_MATCHED",m,r,q,active)
        space=objective("SPACE_MATCHED",m,r,q,active)
        torch.testing.assert_close(full,((m[0,0]-1).square().sum()+(m[1,2]-1).square().sum())/24)
        torch.testing.assert_close(space,((m[0,0,1]-1).square().sum()+(m[1,2,0]-1).square().sum())/24)
        grad,=torch.autograd.grad(space,m)
        self.assertFalse(grad[0,0,0].any())
        self.assertFalse(grad[~active].any())

    def test_adamw_inactive_preserves_momentum_and_parameters(self):
        heads=nn.ModuleList([nn.Linear(2,1) for _ in range(3)])
        opt=torch.optim.AdamW(heads.parameters(),lr=.001,weight_decay=.0001)
        for on in ([True,True,True],[False,True,True]):
            opt.zero_grad(set_to_none=True)
            sum(p.square().sum() for p in heads.parameters()).backward()
            before={p:(p.detach().clone(),copy.deepcopy(opt.state[p])) for p in heads[0].parameters()}
            other=heads[1].weight.detach().clone()
            step_active(opt,heads,torch.tensor([on]))
            self.assertFalse(torch.equal(heads[1].weight,other))
            if not on[0]:
                for p,(weight,state) in before.items():
                    self.assertTrue(state["exp_avg"].any() and p.grad is None)
                    self.assertTrue(torch.equal(p,weight))
                    self.assertTrue(all(torch.equal(opt.state[p][k],v) for k,v in state.items()))

    def test_no_active_batch_skips_entire_step(self):
        heads=nn.ModuleList([nn.Linear(1,1) for _ in range(3)])
        opt=torch.optim.AdamW(heads.parameters())
        sum(p.sum() for p in heads.parameters()).backward()
        step_active(opt,heads,torch.zeros(4,3,dtype=torch.bool))
        self.assertEqual(len(opt.state),0)
        self.assertTrue(all(p.grad is None for p in heads.parameters()))


if __name__=="__main__":
    unittest.main(verbosity=2)
