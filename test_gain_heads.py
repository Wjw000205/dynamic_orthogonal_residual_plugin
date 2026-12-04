"""Small numerical regression tests for the frozen gain action library."""
import io
import json
import unittest

import torch

from gain_heads import LAM, NAMES, fit, load
from orthogonal_bands import cosine_basis


class GainHeads(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)
        rng = torch.Generator().manual_seed(2231)
        cls.x = torch.randn(18,336,21,generator=rng)
        cls.b = torch.randn(18,96,21,generator=rng)
        cls.x[:,:,3] = 1.
        cls.y = cls.b + .12*cls.x[:,-96:] - .05
        with torch.inference_mode():
            cls.bundle, cls.receipt = fit(cls.x,cls.b,cls.y,2027)
        cls.predict = load(cls.bundle)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def test_closed_form_and_action_order(self):
        out = self.predict(self.x,self.b)
        self.assertEqual(out.shape,(18,21,7,96))
        self.assertEqual(out.dtype,torch.float64)
        self.assertTrue(torch.isfinite(out).all())
        self.assertEqual(int(out[:,:,0].count_nonzero()),0)
        # Dual ridge in origin space independently checks normalization, lambda and DCT.
        x = torch.cat([self.x,self.b],1).double().permute(2,0,1)
        scale = x.std(1,correction=0,keepdim=True)
        z = (x-x.mean(1,keepdim=True))/torch.where(scale>1e-8,scale,1.)
        y = (self.y.double()-self.b.double()).permute(2,0,1)
        mean = y.mean(1,keepdim=True)
        gram = z@z.mT
        for j,lam in enumerate(LAM,1):
            v = torch.linalg.solve(gram+lam*len(self.x)*torch.eye(len(self.x),dtype=z.dtype),y-mean)
            expected = (gram@v+mean)@cosine_basis(96)
            torch.testing.assert_close(out[:,:,j],expected.transpose(0,1),rtol=1e-9,atol=1e-10)

    def test_neural_paths_and_target_isolation(self):
        out = self.predict(self.x,self.b)
        for j,name in enumerate(NAMES[5:],5):
            field = out[:,:,j]@cosine_basis(96).T
            self.assertGreater(float(field.abs().max()),1e-6)
            self.assertLessEqual(float(field.abs().max()),1.+1e-10)
            self.assertEqual(self.receipt[name]["steps"],12)
            self.assertEqual(len(self.receipt[name]["curve"]),6)
        changed = self.x.clone()
        changed[:,:,0] += 2.
        other = self.predict(changed,self.b)
        torch.testing.assert_close(out[:,1:],other[:,1:],rtol=0,atol=0)
        self.assertGreater(float((out[:,0]-other[:,0]).abs().max()),1e-6)

    def test_portable_weights_only(self):
        json.dumps(self.receipt,allow_nan=False)
        stream = io.BytesIO()
        torch.save(self.bundle,stream)
        stream.seek(0)
        model = load(torch.load(stream,weights_only=True),"cpu")
        torch.testing.assert_close(model(self.x,self.b),self.predict(self.x,self.b),rtol=0,atol=0)
        with self.assertRaises(ValueError):
            load(dict(self.bundle,names=NAMES[::-1]))
        with self.assertRaises(ValueError):
            model(self.x[:,:-1],self.b)


if __name__=="__main__":
    unittest.main()
