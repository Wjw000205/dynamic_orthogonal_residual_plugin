import math
from pathlib import Path
import tempfile
import unittest

import torch
from torch import nn

from oci_net import Geometry
from oci_runtime import BANK_VERSION, Model, ModelSpec, file_sha
from oci_stable import StableModel, cap_norm, load_predictor


class BoundedRoleFull(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(950727)
        self.spec = ModelSpec(("a", "b", "c"), ("a", "c"), 71, 2, "0"*64, "unit", "role_full")
        self.x = torch.randn(4, 37, 3, dtype=torch.float64)
        self.b = torch.randn(4, 71, 2, dtype=torch.float64)
        self.u = torch.linalg.qr(torch.randn(4, 71, 5, dtype=torch.float64)).Q
        self.owner = torch.tensor([[0, 0, 2, -1, -1], [2, 2, 0, 3, 3], [-1]*5, [0, 0, -1, -1, -1]])
        self.g = Geometry(self.u, self.owner, 5, torch.tensor([0, 1, 0, 1])).validate()
        self.net = StableModel(self.spec).double().eval()

    def test_extreme_updates_are_bounded_and_tangent(self):
        # Exercise a high-gain setting without relying on already-trained checkpoints.
        for block in self.net.structured.blocks:
            with torch.no_grad():
                block.field.weight.mul_(1e4)
                block.gate[-1].weight.fill_(1e4)
                block.birth[-1].weight.fill_(1e4)
        self.net.structured.radial[-1].bias.data.fill_(-1e6)
        blocks = []
        def capture(module, args, result):
            incoming = args[2]
            outgoing, birth, weights = result
            blocks.append((outgoing - incoming - birth, birth, weights))
        hooks = [block.register_forward_hook(capture) for block in self.net.structured.blocks]
        try:
            out = self.net(self.x*40, self.b*30, self.g, "aux")
        finally:
            for hook in hooks:
                hook.remove()
        limit = math.sqrt(self.spec.horizon)
        for msg,birth,w in blocks:
            self.assertTrue(torch.isfinite(w).all())
            for vector in (msg,birth):
                self.assertLessEqual(vector.norm(dim=-2).max().item(),limit+1e-10)
                self.assertGreater(vector.abs().max().item(),1e-8)
                self.assertTrue(torch.equal(vector[2],torch.zeros_like(vector[2])))
        radial = out["raw_radial_update"]
        self.assertLessEqual(radial.norm(dim=1).max().item(),limit+1e-10)
        self.assertLess((radial*out["raw_initial_coefficients"]).sum(1)[0].max().item(),0.)
        dot = (out["raw_tangential_update"]*out["raw_initial_coefficients"]).sum(1)
        torch.testing.assert_close(dot,torch.zeros_like(dot),rtol=0.,atol=1e-10)
        torch.testing.assert_close(out["prediction"],self.b*30+out["component_predictions"].sum(1))
        self.assertTrue(torch.isfinite(out["prediction"]).all())

    def test_nonzero_updates_respect_rotations_and_slot_permutations(self):
        for module in self.net.modules():
            if isinstance(module, nn.Linear):
                torch.nn.init.normal_(module.weight, std=.5)
        first=self.net(self.x,self.b,self.g,"aux")
        self.assertGreater((first["prediction"]-self.b).abs().max().item(),1e-3)
        rotated = self.u.clone()
        for n in range(len(self.x)):
            for mask in self.g.masks()[n]:
                r = int(mask.sum())
                if r:
                    rotation = torch.linalg.qr(torch.randn(r,r,dtype=self.u.dtype)).Q
                    rotated[n,:,mask] = rotated[n,:,mask] @ rotation
        perm = torch.tensor([4, 2, 3, 0, 1])
        owner = torch.where(self.owner>=0,perm[self.owner],-1)
        second=self.net(self.x,self.b,Geometry(rotated,owner,5,self.g.state),"aux")
        torch.testing.assert_close(second["prediction"],first["prediction"],atol=1e-9,rtol=1e-9)
        torch.testing.assert_close(second["component_predictions"][:,perm],first["component_predictions"],
                                   atol=1e-9,rtol=1e-9)

    def test_zero_anchor_birth_gradient_and_zero_initialization(self):
        self.net.initial.weight.data.zero_()
        self.net.initial.bias.data.zero_()
        out = self.net(self.x,self.b,self.g,"aux")
        torch.testing.assert_close(out["prediction"],self.b,atol=0.,rtol=0.)
        target = torch.randn_like(self.b)
        (out["prediction"]-target).square().mean().backward()
        for block in self.net.structured.blocks:
            self.assertGreater(block.birth[-1].weight.grad.abs().sum().item(),0.)
        self.net.structured.blocks[0].birth[-1].bias.data.fill_(.1)
        out = self.net(self.x,self.b,self.g,"aux")
        self.assertGreater(out["final_coefficients"].abs().sum().item(),0.)
        torch.testing.assert_close(out["raw_radial_update"],torch.zeros_like(out["raw_radial_update"]))

    def test_shape_compatible_weights_and_versioned_loading(self):
        from dataclasses import replace
        with tempfile.TemporaryDirectory() as tmp:
            bank_path=Path(tmp)/"bank.pt"
            tensors=dict(union=self.u[:2].float(),owner=self.owner[:2],mean=torch.zeros(20),std=torch.ones(20),
                         centers=torch.zeros(0,20),support=torch.ones(2),cutoff=torch.tensor(0.))
            meta=dict(channels=self.spec.channels,targets=self.spec.targets,indices=[0,2],scale=self.spec.scale,
                      context_window=None,min_support=1)
            meta["global"]=True
            torch.save(dict(version=BANK_VERSION,tensors=tensors,meta=meta),bank_path)
            spec=replace(self.spec,bank_sha=file_sha(bank_path))
            torch.manual_seed(113)
            old=Model(spec)
            torch.manual_seed(113)
            stable=StableModel(spec)
            for key,p in old.state_dict().items():
                self.assertTrue(torch.equal(p,stable.state_dict()[key]),key)
            stable.load_state_dict(old.state_dict(),strict=True)
            artifact=Path(tmp)/"bounded.pt"
            stable.save(artifact,dict(seed=113))
            with self.assertRaises(ValueError):
                Model.load(artifact)
            saved=load_predictor(artifact,bank_path)
            expected=saved.predict(self.x.float(),self.b.float(),spec.channels,spec.targets)
            torch.testing.assert_close(expected,stable(self.x.float(),self.b.float(),saved.bank(self.x.float(),self.b.float())))
            old.save(artifact,dict(seed=113))
            with self.assertRaises(ValueError):
                StableModel.load(artifact)

    def test_norm_computation_with_large_float32_coordinates(self):
        x = torch.tensor([[3e27,4e27],[0.,0.]],dtype=torch.float32,requires_grad=True)
        y = cap_norm(x,1,2.)
        torch.testing.assert_close(y,torch.tensor([[1.2,1.6],[0.,0.]]))
        y.sum().backward()
        self.assertTrue(torch.isfinite(x.grad).all())


if __name__ == "__main__":
    unittest.main()
