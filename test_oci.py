import inspect
import tempfile
from pathlib import Path
import unittest

import torch
from oci_net import Config, Geometry, OCINet


class Structure(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(9127)
        self.x = torch.randn(3, 13, 4, dtype=torch.float64)
        self.b = torch.randn(3, 73, 2, dtype=torch.float64)
        u = torch.linalg.qr(torch.randn(3,73,6,dtype=torch.float64))[0]
        owner = torch.tensor([[1,1,3,0,-1,-1],[2,2,2,1,3,3],[-1]*6])
        self.g = Geometry(u, owner, 5).validate(1e-11)
        self.net = OCINet(Config(4,(3,0))).double().eval()
        for block in self.net.blocks:
            for net in (block.gate, block.birth):
                torch.nn.init.normal_(net[-1].weight, std=.15)
        torch.nn.init.normal_(self.net.radial[-1].weight, std=.15)

    def out(self,g=None):
        return self.net(self.x,self.b,g or self.g,True)

    def close(self,a,b):
        torch.testing.assert_close(a,b,rtol=1e-9,atol=1e-10)

    def test_membership_gain_and_risk(self):
        o = self.out()
        u, mask = self.g.columns(), self.g.masks()
        q = u[:,None]*mask[:,:,None]
        parts = o["component_predictions"]
        self.close(q @ (q.mT @ parts),parts)
        flat = parts.flatten(2)
        gram = flat @ flat.mT
        self.close(gram,torch.diag_embed(gram.diagonal(dim1=-2,dim2=-1)))
        delta = parts.sum(1)
        self.close(o["final_prediction"],self.b+delta)
        e = torch.randn_like(self.b)
        gain = (2*e[:,None]*parts-parts.square()).sum((2,3))
        self.close(gain.sum(1),(e.square()-(e-delta).square()).sum((1,2)))
        target = u.mT @ e
        self.close((e-delta).square().sum(),(e-u@target).square().sum()+(target-o["final_coefficients"]).square().sum())
        self.close(o["final_prediction"][2],self.b[2])

    def test_basis_and_slot_symmetries(self):
        rotated = self.g.basis.clone()
        for n in range(len(rotated)):
            for mask in self.g.masks()[n]:
                r = int(mask.sum())
                if r:
                    rot = torch.linalg.qr(torch.randn(r,r,dtype=rotated.dtype))[0]
                    rotated[n,:,mask] = rotated[n,:,mask] @ rot
        o = self.out()
        self.close(self.out(Geometry(rotated,self.g.owner,5))["final_prediction"],o["final_prediction"])
        perm = torch.tensor([3,0,4,1,2])
        ids = torch.where(self.g.owner>=0,perm[self.g.owner],-1)
        p = self.out(Geometry(self.g.basis,ids,5))
        self.close(p["component_predictions"][:,perm],o["component_predictions"])
        self.close(p["final_prediction"],o["final_prediction"])

    def test_joint_tangent_singletons(self):
        for r in (1,4):
            geometry = Geometry(self.g.basis[:,:,:r],torch.arange(r).expand(3,-1),r)
            out = self.out(geometry)
            a, t, radial = (out[key] for key in ("initial_coefficients","tangential_update","radial_update"))
            unit = a/a.norm(dim=1,keepdim=True)
            self.close((unit*t).sum(1),torch.zeros_like(t[:,0]))
            self.close(radial,unit*(unit*radial).sum(1,keepdim=True))
            if r==1:
                self.close(t,torch.zeros_like(t))
            else:
                self.assertGreater(t.abs().max().item(),1e-5)
            target = torch.randn_like(a)
            err = target-a
            rt = (unit*err).sum(1,keepdim=True)
            self.close((out["final_coefficients"]-target).square().sum(),
                       ((unit*radial).sum(1,keepdim=True)-rt).square().sum()+(t-err+unit*rt).square().sum())

    def test_zero_birth_and_no_slots(self):
        self.net.initial.requires_grad_(False)
        self.net.initial.weight.zero_()
        self.net.initial.bias.zero_()
        out = self.out()
        self.assertGreater(out["final_coefficients"].abs().max().item(),1e-5)
        out["final_prediction"].square().sum().backward()
        self.assertGreater(self.net.blocks[0].birth[-1].weight.grad.abs().sum().item(),0)
        g = Geometry(self.g.basis[:,:,:0],self.g.owner[:,:0],0)
        self.close(self.out(g)["final_prediction"],self.b)
        self.net.initial.bias.fill_(1e-8)
        small = self.out()
        self.close(small["radial_update"],torch.zeros_like(small["radial_update"]))

    def test_freeze_and_identity(self):
        net = OCINet(Config(4,(3,0))).double().set_stage("A")
        with torch.no_grad():
            anchor = net(self.x,self.b,self.g,True)
        net.set_stage("B")
        start = net(self.x,self.b,self.g,True)
        self.close(anchor["final_prediction"],start["final_prediction"])
        self.assertTrue(torch.equal(start["final_coefficients"],start["initial_coefficients"]))
        snapshot = {k:v.clone() for k,v in net.state_dict().items() if k.startswith(("encoder.","initial."))}
        opt = torch.optim.AdamW(filter(lambda p:p.requires_grad,net.parameters()),lr=.001)
        for _ in range(3):
            net.train()
            self.assertFalse(net.encoder.training or net.initial.training)
            opt.zero_grad()
            net(self.x,self.b,self.g).square().mean().backward()
            opt.step()
        self.assertTrue(torch.equal(start["initial_coefficients"],net(self.x,self.b,self.g,True)["initial_coefficients"]))
        for k,v in snapshot.items():
            self.assertTrue(torch.equal(v,net.state_dict()[k]))

    def test_edges_grouping_and_legal_inputs(self):
        self.assertEqual(list(inspect.signature(self.net.forward).parameters),["x","b","geometry","diagnostics"])
        full = self.out()
        local = OCINet(Config(4,(3,0),mode="local")).double().eval()
        local.load_state_dict(self.net.state_dict())
        other = local(self.x,self.b,self.g,True)
        self.assertGreater((full["final_prediction"]-other["final_prediction"]).abs().max().item(),1e-6)
        for pi in other["interaction_summary"]:
            self.close(pi,torch.diag_embed(pi.diagonal(dim1=-2,dim2=-1)))
        owner = torch.where(self.g.owner>=0,0,-1)
        self.assertGreater((full["final_prediction"]-self.out(Geometry(self.g.basis,owner,1))["final_prediction"]).abs().max().item(),1e-6)

    def test_zero_initialized_birth_first_gradient(self):
        net = OCINet(Config(1,(0,))).set_stage("B")
        net.initial.weight.zero_()
        net.initial.bias.zero_()
        x,b = torch.randn(4,3,1),torch.randn(4,11,1)
        g = Geometry(torch.linalg.qr(torch.randn(4,11,3))[0],torch.tensor([[0,2,2]]).expand(4,-1),3)
        out = net(x,b,g,True)
        self.assertTrue(torch.equal(out["final_prediction"],b))
        (out["final_prediction"]-torch.randn_like(b)).square().sum().backward()
        for block in net.blocks:
            self.assertGreater(block.birth[-1].weight.grad.norm().item(),0.)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"oci.pt"
            net.save(path)
            loaded = OCINet.load(path)
            self.assertEqual(loaded.stage,"B")
            torch.testing.assert_close(net(x,b,g),loaded(x,b,g),rtol=0,atol=0)


if __name__ == "__main__":
    unittest.main(verbosity=2)

