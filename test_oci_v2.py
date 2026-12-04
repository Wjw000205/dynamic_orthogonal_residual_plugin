import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from dataclasses import replace

import torch

from oci_net import Geometry
from oci_runtime import Bank,Model,ModelSpec,Predictor,load_predictor

HERE = Path(__file__).resolve().parent


class Deployment(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(73513)
        torch.set_num_threads(1)
        self.spec = ModelSpec(("a","b","c"),("c","a"),71,2,"0"*64,"unit","cross_refine",width=16,hidden=8)
        self.x,self.b=torch.randn(3,13,3),torch.randn(3,71,2)
        u=torch.linalg.qr(torch.randn(2,71,4)).Q
        owner=torch.tensor([[1,1,3,-1],[-1,-1,-1,-1]])
        tensors=dict(union=u,owner=owner,mean=torch.zeros(20),std=torch.ones(20),centers=torch.zeros(0,20),
                     cutoff=torch.tensor(0.),support=torch.ones(2))
        self.bank=Bank(tensors,{"context_window":None,"indices":[2,0],"global":True})
        self.net=Model(self.spec).eval()
        for m in self.net.modules():
            if isinstance(m,torch.nn.Linear):
                torch.nn.init.normal_(m.weight,std=.08)
        self.g=Geometry(u[[0,1,0]],owner[[0,1,0]],5,torch.tensor([0,1,0])).validate()

    def test_schema_and_targets(self):
        p=Predictor(self.net,self.bank,"cpu")
        ref=p.predict(self.x,self.b,self.spec.channels,self.spec.targets,True)
        out=p.predict(self.x[:,:,[2,0,1]],self.b.flip(-1),("c","a","b"),("a","c"),True)
        for key in ("prediction","raw_initial_coefficients","component_predictions","final_coefficients"):
            torch.testing.assert_close(ref[key],out[key].flip(-1))
        for ids in (("a","b"),("a","b","b"),("a","b","d")):
            with self.assertRaises(ValueError):
                p.predict(self.x,self.b,ids,self.spec.targets)
        with self.assertRaises(ValueError):
            p.predict(self.x,self.b,self.spec.channels,("a","b"))
        with self.assertRaises(ValueError):
            p.predict(self.x,self.b[:,:50],self.spec.channels,self.spec.targets)
        with self.assertRaisesRegex(ValueError,"collision"):
            Model(replace(self.spec,channels=tuple(str(i) for i in range(33)),targets=("0",),width=32))

    def test_raw_and_executed_gate(self):
        for enabled in (True,False):
            self.net.enabled.fill_(enabled)
            o=self.net(self.x,self.b,self.g,"aux")
            raw=sum(o[k] for k in ("raw_initial_coefficients","raw_readout_update","raw_radial_update","raw_tangential_update","raw_direct_update"))
            torch.testing.assert_close(raw,o["raw_final_coefficients"])
            torch.testing.assert_close(raw*enabled,o["final_coefficients"])
            torch.testing.assert_close(self.b+o["component_predictions"].sum(1),o["prediction"])
            self.assertGreater(raw.abs().max().item(),0)
            torch.testing.assert_close(o["prediction"][1],self.b[1])

    def test_orthogonal_group_actions(self):
        net,x,b=self.net.double(),self.x.double(),self.b.double()
        g=Geometry(self.g.basis.double(),self.g.owner,5,self.g.state)
        o=net(x,b,g,"aux")
        q=g.columns()[:,None]*g.masks()[:,:,None]
        parts=o["component_predictions"]
        torch.testing.assert_close(q@(q.mT@parts),parts,atol=2e-6,rtol=1e-5)
        gram=parts.flatten(2)@parts.flatten(2).mT
        torch.testing.assert_close(gram,torch.diag_embed(gram.diagonal(dim1=-2,dim2=-1)),atol=1e-6,rtol=1e-5)
        u=g.basis.clone()
        u[:,:,:2]=u[:,:,:2]@torch.linalg.qr(torch.randn(2,2,dtype=u.dtype)).Q
        other=Geometry(u,torch.where(g.owner>=0,4-g.owner,-1),5,g.state)
        torch.testing.assert_close(o["prediction"],net(x,b,other),atol=1e-9,rtol=1e-9)
        torch.testing.assert_close((o["raw_base_coefficients"]*o["raw_tangential_update"]).sum(1),
                                   torch.zeros_like(b[:,0]),atol=1e-10,rtol=1e-10)
        with torch.no_grad():
            net.initial.weight.zero_()
            net.initial.bias.zero_()
            net.base.net[-1].weight.zero_()
            net.base.net[-1].bias.zero_()
        out=net(x,b,g,"aux")
        self.assertGreater(out["final_coefficients"].abs().max().item(),0)
        out["prediction"].square().mean().backward()
        self.assertGreater(net.structured.blocks[0].birth[-1].weight.grad.abs().max().item(),0)

    def test_versions_and_outside_cwd(self):
        m=HERE/"reports_oci_v2/core/2027/base_only.pt"
        bank=HERE/"reports_oci_v2/banks/core-2027.pt"
        with self.assertRaisesRegex(ValueError,"SHA"):
            load_predictor(m,HERE/"reports_oci_v2/banks/core-2028.pt")
        with self.assertRaisesRegex(ValueError,"incompatible"):
            Model.load(HERE/"reports_oci/runs/2027/full/selected.pt")
        code="""import sys,torch
from oci_runtime import load_predictor
from infer_oci import load_predictor as legacy
p=load_predictor(sys.argv[1],sys.argv[2]); x=torch.zeros(2,96,4); b=torch.ones(2,16,1)
y=p.predict(x,b,p.model.spec.channels,p.model.spec.targets)
assert torch.isfinite(y).all() and legacy(sys.argv[3])(x,b).shape==y.shape
print(y.sum().item())
"""
        with tempfile.TemporaryDirectory() as tmp:
            out=subprocess.check_output([sys.executable,"-c",code,str(m),str(bank),str(HERE/"reports_oci/runs/2027/full")],
                                  cwd=tmp,env={**os.environ,"PYTHONPATH":str(HERE)},text=True)
        p=load_predictor(m,bank)
        y=p.predict(torch.zeros(2,96,4),torch.ones(2,16,1),p.model.spec.channels,p.model.spec.targets)
        self.assertEqual(float(out.strip()),y.sum().item())


if __name__=="__main__":
    unittest.main()
