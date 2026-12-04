import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import torch

from oci_net import Geometry
from oci_runtime import BANK_VERSION, Model, ModelSpec, file_sha
from oci_stable import StableModel
from weather_split_model import ARMS, SplitModel, load_predictor, make_branch


class SplitCorrections(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(915)
        torch.set_num_threads(1)
        self.spec = ModelSpec(("a", "b", "c"), ("b", "a"), 13, 2, "0"*64, "native", "initial")
        self.anchor = Model(self.spec).double().eval()
        self.x = torch.randn(4, 21, 3, dtype=torch.float64)
        self.b = torch.randn(4, 13, 2, dtype=torch.float64)
        self.u = torch.linalg.qr(torch.randn(4, 13, 4, dtype=torch.float64)).Q
        self.owner = torch.tensor([[2,2,0,-1],[0,1,3,1],[-1]*4,[1,-1,-1,-1]])
        self.g = Geometry(self.u,self.owner,4,torch.tensor([0,0,1,0])).validate()

    def trained_fixture(self):
        model = make_branch(self.anchor,"joint",2027).eval()
        with torch.no_grad():
            for block in model.structured.blocks:
                block.gate[-1].weight.normal_(0,.2)
                block.birth[-1].weight.normal_(0,.2)
            model.structured.radial[-1].bias.fill_(-.17)
        return model

    @torch.inference_mode()
    def test_initialization_and_separate_branches_match_same_weight_joint(self):
        joint = self.trained_fixture()
        saved = joint.state_dict()
        ref = StableModel(replace(self.spec,kind="role_full")).double().eval()
        ref.load_state_dict(saved)
        legacy = ref(self.x,self.b,self.g,"aux")
        for branch in ARMS:
            net = make_branch(self.anchor,branch,2027).eval()
            net.load_state_dict({k:saved[k] for k in net.state_dict()})
            aux = net(self.x,self.b,self.g,"aux")
            expected_r = legacy["raw_radial_update"] if branch!="tangent" else torch.zeros_like(aux["raw_radial_update"])
            expected_t = legacy["raw_tangential_update"] if branch!="radial" else torch.zeros_like(aux["raw_tangential_update"])
            self.assertTrue(torch.equal(aux["raw_radial_update"],expected_r),branch)
            self.assertTrue(torch.equal(aux["raw_tangential_update"],expected_t),branch)
            self.assertTrue(torch.equal(aux["final_coefficients"],legacy["raw_initial_coefficients"]+expected_r+expected_t))
            if branch=="joint":
                self.assertTrue(torch.equal(aux["prediction"],legacy["prediction"]))
            torch.testing.assert_close(self.b+aux["component_predictions"].sum(1),aux["prediction"])
            self.assertGreater((aux["prediction"]-self.b).abs().max().item(),1e-5)
            if branch=="tangent":
                self.assertFalse(hasattr(net.structured,"radial"))
            net.enabled.fill_(False)
            off = net(self.x,self.b,self.g,"aux")
            self.assertTrue(torch.equal(off["prediction"],self.b))
            self.assertTrue(torch.equal(off["raw_final_coefficients"],aux["raw_final_coefficients"]))

    def test_frozen_anchor_projection_and_gate_on_update(self):
        joint = self.trained_fixture()
        expected = joint(self.x,self.b,self.g,"aux")
        a0 = expected["raw_initial_coefficients"]
        self.assertGreater(expected["raw_radial_update"].abs().max().item(),1e-6)
        self.assertGreater(expected["raw_tangential_update"].abs().max().item(),1e-6)
        dot = (a0*expected["raw_tangential_update"]).sum(1)
        torch.testing.assert_close(dot,torch.zeros_like(dot),rtol=0,atol=1e-10)
        for branch in ARMS:
            net=make_branch(self.anchor,branch,2027)
            self.assertFalse(net.initial.training or net.encoder.training)
            first=net(self.x,self.b,self.g,"aux")
            self.assertTrue(torch.equal(first["raw_final_coefficients"],a0))
            params = [p for p in net.parameters() if p.requires_grad]
            opt=torch.optim.AdamW(params,lr=.001)
            for _ in range(3):
                opt.zero_grad()
                net(self.x,self.b,self.g).square().mean().backward()
                opt.step()
            result=net(self.x,self.b,self.g,"aux")
            self.assertTrue(torch.equal(result["raw_initial_coefficients"],a0))
            self.assertGreater((result["raw_final_coefficients"]-a0).abs().max().item(),1e-8)

    def test_joint_replays_stable_training_steps(self):
        seed=2029
        joint=make_branch(self.anchor,"joint",seed)
        torch.manual_seed(seed+129)
        old=StableModel(joint.spec).double()
        old.encoder.load_state_dict(self.anchor.encoder.state_dict())
        old.initial.load_state_dict(self.anchor.initial.state_dict())
        old.encoder.requires_grad_(False)
        old.initial.requires_grad_(False)
        old.train()
        target=torch.randn_like(self.b)
        optimizers=[torch.optim.AdamW(filter(lambda p:p.requires_grad,m.parameters()),lr=.001)
                    for m in (joint,old)]
        for _ in range(3):
            for m,opt in zip((joint,old),optimizers):
                opt.zero_grad()
                (m(self.x,self.b,self.g)-target).square().mean().backward()
                opt.step()
            self.assertTrue(all(torch.equal(v,old.state_dict()[k]) for k,v in joint.state_dict().items()))

    def test_near_zero_rule_and_empty_slots(self):
        self.anchor.initial.weight.data.zero_()
        self.anchor.initial.bias.data.zero_()
        joint = self.trained_fixture()
        for branch in ARMS:
            net=make_branch(self.anchor,branch,2027)
            net.load_state_dict({k:joint.state_dict()[k] for k in net.state_dict()})
            aux=net(self.x,self.b,self.g,"aux")
            self.assertEqual(aux["raw_radial_update"].abs().max().item(),0)
            if branch=="radial":
                self.assertTrue(torch.equal(aux["prediction"],self.b))
            else:
                self.assertGreater(aux["raw_tangential_update"].abs().max().item(),1e-6)
            empty=Geometry(self.u[:,:,:0],self.owner[:,:0],0,self.g.state)
            self.assertTrue(torch.equal(net(self.x,self.b,empty),self.b))

    def test_binding_and_versioned_reload(self):
        with tempfile.TemporaryDirectory() as dirname:
            root=Path(dirname)
            bank_path=root/"bank.pt"
            meta=dict(channels=self.spec.channels,targets=self.spec.targets,indices=[1,0],
                      context_window=None,scale="native",min_support=1)
            meta["global"]=True
            tensors=dict(union=self.u[:2].float(),owner=self.owner[:2],mean=torch.zeros(20),std=torch.ones(20),
                         centers=torch.empty(0,20),cutoff=torch.tensor(0.),support=torch.ones(2))
            torch.save(dict(version=BANK_VERSION,tensors=tensors,meta=meta),bank_path)
            anchor=Model(replace(self.spec,bank_sha=file_sha(bank_path)))
            for branch in ARMS:
                net=make_branch(anchor,branch,2027).eval()
                net.save(root/"model.pt",dict(test=True))
                pred=load_predictor(root/"model.pt",bank_path)
                x,b=self.x.float(),self.b.float()
                aux=pred.predict(x,b,self.spec.channels,self.spec.targets,True)
                self.assertTrue(torch.equal(aux["prediction"],net(x,b,pred.bank(x,b))))
                self.assertEqual(pred.model.arm,branch)
                with self.assertRaises(ValueError):
                    StableModel.load(root/"model.pt")
            with self.assertRaisesRegex(ValueError,"unknown"):
                make_branch(anchor,"bad",2027)


if __name__=="__main__":
    unittest.main()
