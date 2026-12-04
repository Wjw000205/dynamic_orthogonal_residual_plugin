import copy
from pathlib import Path
import tempfile
import unittest
import torch

from component_v06 import COORDINATE_READOUT,ComponentPlugin
from plugin import Plugin
from verify_v06 import coeff_loss


class CoordinateReadoutTests(unittest.TestCase):
    def test_full_coefficient_access_and_equivariance(self):
        parent=Plugin.load("reports_v05/runs/2027/dct/SPACE_MATCHED.pt")
        p=ComponentPlugin.from_legacy(parent,6,version=COORDINATE_READOUT)
        torch.manual_seed(104)
        ctx=torch.randn(4,2,96)
        queries=torch.randn(4,16,2,4)
        j=torch.zeros(4,dtype=torch.long)
        with torch.no_grad(): p.predictor.readout[-1].weight.normal_(0,.1)
        _,q,mask,m,a,v,features=p.compute(ctx,queries,j)
        for k,keep in enumerate(mask[0]):
            target=q[0,k,:,keep].T
            torch.testing.assert_close(features[0,k,keep,0,:16],target)
            sv=torch.linalg.svdvals(features[0,k,keep,0,:])
            self.assertGreaterEqual(float(sv.min()),1-3e-5)
        r=torch.randn(4,16,2)
        space=coeff_loss(q,m,r)
        risk=(v.sum(1)-r).square().mean()
        params=[*p.predictor.parameters(),p.rotations[0]]
        grads=torch.autograd.grad(space,params,retain_graph=True)
        for x,y in zip(grads,torch.autograd.grad(risk,params)):
            torch.testing.assert_close(x,y,atol=3e-5,rtol=2e-5)
        gauge=torch.tensor([[.8,-.6],[.6,.8]])
        p.union[0,:,:2]=p.union[0,:,:2]@gauge
        _,_,_,_,new_a,new_v,_=p.compute(ctx,queries,j)
        torch.testing.assert_close(new_a[:,0,:2],gauge.T@a[:,0,:2],atol=3e-5,rtol=2e-5)
        torch.testing.assert_close(new_v,v,atol=3e-5,rtol=2e-5)

    def test_versioned_binding_and_restart(self):
        parent=Plugin.load("reports_v05/runs/2027/dct/SPACE_MATCHED.pt")
        model=ComponentPlugin.from_legacy(parent,6,version=COORDINATE_READOUT)
        model.select([1.],[0.],[0])
        with tempfile.TemporaryDirectory() as td:
            cp=Path(td)/"model.pt"
            model.save(cp)
            restored=Plugin.load(cp)
            x=torch.randn(4,96,4);b=torch.randn(4,16,1)
            self.assertTrue(torch.equal(restored.prepare_inference()(x,b,return_aux=False),b))
        model.predictor.time_coordinates.zero_()
        with self.assertRaises(ValueError): model(x,b)
        with self.assertRaises(ValueError): model.prepare_inference()


if __name__=="__main__":
    unittest.main()
