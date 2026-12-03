import hashlib
import inspect
import unittest

import numpy as np
import torch
from torch import nn
from cache import FrozenNative,split_audit
from geometry import Moments,solve,dictionary,descriptors
from plugin import Plugin,context,evaluate_explanation


class ProtocolTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(2027)
        self.x=torch.randn(9,19,4)
        self.b=torch.randn(9,12,2)
        self.y=torch.randn_like(self.b)
        self.p=Plugin(12,[2,0]).eval()
        u=torch.linalg.qr(torch.randn(12,6))[0]
        for k in range(3):
            self.p.q[0,k,:,:2]=u[:,2*k:2*k+2]
            self.p.mask[0,k,:2]=True

        self.p.mark_ready("unit-frame")
        self.p.select([1],[0],[0])

    def test_orthogonal_attribution_and_scalar_edits(self):
        out=self.p(self.x,self.b)
        v=out["components"]
        y=out["prediction"]
        torch.testing.assert_close(y,self.b+v.sum(1))
        gain=evaluate_explanation(out,self.y)["gain"]
        for k in range(3):
            for l in range(k):
                self.assertLess((v[:,k]*v[:,l]).sum((1,2)).abs().max(),1e-5)
            change=((self.y-y+v[:,k]).square()-(self.y-y).square()).mean((1,2))
            torch.testing.assert_close(change,gain[:,k],atol=1e-6,rtol=1e-5)
        for alpha in [0,.5,1.,1.5]:
            actual=((self.y-self.b).square()-(self.y-self.b-alpha*v.sum(1)).square()).mean((1,2))
            expected=(2*alpha*(self.y-self.b)[:,None]*v-alpha**2*v.square()).mean((2,3)).sum(1)
            torch.testing.assert_close(actual,expected,atol=1e-6,rtol=1e-5)

    def test_gauge_and_descriptor(self):
        before=self.p(self.x,self.b)
        for k in range(3):
            u=self.p.q[0,k,:,:2]
            old=descriptors(u.numpy())
            u.copy_(u@torch.linalg.qr(torch.randn(2,2))[0])
            after=descriptors(u.numpy())
            for name in ("bands","roughness","coverage"):
                np.testing.assert_allclose(old[name],after[name],atol=1e-6)
        self.p.select([1],[0],[0])
        out=self.p(self.x,self.b)
        torch.testing.assert_close(out["prediction"],before["prediction"])
        torch.testing.assert_close(evaluate_explanation(out,self.y)["gain"],evaluate_explanation(before,self.y)["gain"])

    def test_indefinite_operator_identity_and_compression(self):
        for h in [12,205]:
            rng=np.random.default_rng(3)
            r=rng.normal(size=(32,h,2))
            m=r[:,None]+rng.normal(size=(32,3,h,2))
            m[:,2]=-r
            mom=Moments(h)
            for s in np.array_split(np.arange(32),5):
                mom.add(r[s],m[s])
            ops=mom.ops/mom.n
            self.assertLess(np.linalg.eigvalsh(ops[2])[0],0)
            groups,info=solve(ops,.001)
            self.assertGreaterEqual(info["refined"],info["greedy"]-1e-10)
            predicted=np.zeros_like(r)
            trace=0
            for k,q in enumerate(groups):
                trace+=np.sum(q*(ops[k]@q))
                u=mom.D@q
                predicted+=u@(u.T@m[:,k])
            self.assertAlmostEqual(trace,np.mean(r*r-(r-predicted)**2),places=10)
            u=np.column_stack(groups)
            np.testing.assert_allclose(u.T@u,np.eye(u.shape[1]),atol=1e-12)

    def test_zero_rank_gate_fallback_and_shapes(self):
        empty,info=solve(np.zeros((3,8,8)),1e-8)
        self.assertTrue(all(v.shape==(8,0) for v in empty))
        p=Plugin(7,[0]).eval()
        for length in (1,8,130):
            b=torch.ones(2,7,1)
            out=p(torch.ones(2,length,1),b)
            self.assertTrue(torch.equal(out["prediction"],b))
        self.p.fit_router(context(self.x,self.b,self.p.indices))
        self.p.select([1],[0],[0])
        out=self.p(self.x,self.b)
        self.assertTrue((out["state_id"]==0).all())
        self.assertGreater(out["components"].abs().sum(),0)
        self.p.select([0],[1],[0])
        out=self.p(self.x,self.b)
        self.assertTrue(torch.equal(out["prediction"],self.b))
        self.assertEqual(out["components"].abs().sum(),0)

    def test_causal_batch_and_frozen_native(self):
        self.assertNotIn("y_future",inspect.signature(self.p.forward).parameters)
        out=self.p(self.x,self.b)
        evaluate_explanation(out,self.y*19)
        torch.testing.assert_close(out["prediction"][:1],self.p(self.x[:1],self.b[:1])["prediction"])
        model=nn.Sequential(nn.Linear(4,4),nn.Dropout(.8))
        wrap=FrozenNative(model,12,[2,0],self.p)
        before=[v.clone() for v in model.parameters()]
        wrap.train()
        self.assertFalse(model.training)
        opt=torch.optim.AdamW(wrap.plugin.parameters())
        wrap(self.x)["prediction"].square().mean().backward()
        opt.step()
        self.assertTrue(all(v.grad is None and torch.equal(v,w) for v,w in zip(model.parameters(),before)))

    def test_split_integrity(self):
        for h in (96,336,720):
            audit=split_audit(8640,11520,14400,h)
            for name,s in audit.items():
                origins=np.arange(s["start"],s["stop"]-h+1)
                self.assertEqual(len(origins),s["windows"])
                self.assertTrue(np.all(origins+h<=s["stop"]))
            self.assertEqual(audit["geom"]["passed"],h!=720)
        torch.testing.assert_close(torch.from_numpy(dictionary(205).T@dictionary(205)),torch.eye(64,dtype=torch.float64))

if __name__=="__main__":
    torch.set_num_threads(1)
    unittest.main(verbosity=2)
