import copy
import tempfile
import unittest
from pathlib import Path

import torch

from component_v06 import (PRIVATE_READOUT,WIDE_READOUT,ComponentPlugin,
                           FixedReadoutSpec,balanced)
from mechanism_v03 import CFG,COLS
from plugin import Plugin,context
from verify_v06 import coeff_loss


def fixture(cap,version=PRIVATE_READOUT):
    rank=8
    spec=FixedReadoutSpec(10,rank,16,version,tuple(range(cap)),64)
    model=ComponentPlugin(16,[0,1],dict(columns=COLS,target_indices=[0,1]),CFG(2027),
                          spec,[8,8,3,0,5])
    for j,r in enumerate(model.ranks):
        model.union[j,:,:r]=torch.linalg.qr(torch.randn(16,r))[0]
        model.owner[j,:r]=torch.tensor(balanced(r,cap))
    for net in model._readouts():
        torch.nn.init.normal_(net.readout[-1].weight,std=.05)
    model.mark_ready("multitarget-fixed-fixture")
    model.eval().validate()
    return model


class PrivateReadoutTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(541)

    def test_geometry_and_public_paths(self):
        for k,ver in [(1,PRIVATE_READOUT),(3,PRIVATE_READOUT),(7,PRIVATE_READOUT),(3,WIDE_READOUT)]:
            with self.subTest(k=k,version=ver):
                model=fixture(k,ver)
                x=torch.randn(3,96,4)
                b=torch.randn(3,16,2)
                model.nproto.fill_(3)
                model.mean.zero_()
                model.std.fill_(1)
                model.centers[:3]=context(x,b,model.indices,model.cfg)
                model.cutoff.fill_(1e6)
                model.support.fill_(100)
                model.select([1.],[0.],[0])
                out=model(x,b)
                self.assertEqual(out["state_id"].tolist(),[1,2,3])
                self.assertEqual(out["raw_R"].tolist(),[8,3,0])
                self.assertEqual(out["raw_K"].tolist(),[k,min(k,3),0])
                self.assertEqual(out["raw_components"].shape,(3,10,16,2))
                q=out["raw_geometry_columns"]
                v=out["raw_components"]
                torch.testing.assert_close(q@(q.mT@v),v,atol=3e-5,rtol=2e-5)
                torch.testing.assert_close(q@out["raw_coefficients"],v)
                torch.testing.assert_close(q.transpose(1,2).flatten(2).mT@q.transpose(1,2).flatten(2),
                                           torch.diag_embed(out["raw_basis_mask"].flatten(1).float()),atol=3e-5,rtol=2e-5)
                torch.testing.assert_close(out["raw_prediction"],b+v.sum(1))
                self.assertTrue(v[0].any())
                self.assertFalse(v[2].any())
                for on in (True,False):
                    model.select([1.],[0. if on else 2.],[0])
                    with tempfile.TemporaryDirectory() as td:
                        path=Path(td)/"fixture.pt"
                        model.save(path)
                        restored=Plugin.load(path)
                    aux=restored(x,b)
                    snap=restored.prepare_inference()
                    for key in ("raw_components","prediction","raw_coefficients","state_id","executed_K"):
                        torch.testing.assert_close(snap(x,b)[key],aux[key])
                    torch.testing.assert_close(restored(x,b,return_aux=False),snap(x,b,return_aux=False))
                    torch.testing.assert_close(aux["raw_components"],v)
                    torch.testing.assert_close(aux["prediction"],b+v.sum(1) if on else b)
                    with self.assertRaises(TypeError):
                        restored(x,b,y=torch.zeros_like(b))

    def test_private_gradient_and_update(self):
        model=fixture(3)
        ctx=torch.randn(6,2,96)
        query=torch.randn(6,16,2,4)
        state=torch.tensor([0,1,2,3,4,0])
        target=torch.randn(6,16,2)
        for k in range(3):
            p=copy.deepcopy(model)
            v=p.compute(ctx,query,state)[5]
            # Full graph Jacobian of other outputs against the k bank.
            others=[l for l in range(3) if l!=k]
            direction=torch.randn_like(v[:,others])
            g=torch.autograd.grad((v[:,others]*direction).sum(),tuple(p.predictor[str(k)].parameters()))
            self.assertTrue(all(torch.count_nonzero(t)==0 for t in g))
            _,q,_,m,*_=p.compute(ctx,query,state,torch.tensor([k]))
            opt=torch.optim.AdamW(p.predictor.parameters(),lr=.001)
            coeff_loss(q,m,target).backward()
            for l in others:
                self.assertTrue(all(t.grad is None for t in p.predictor[str(l)].parameters()))
            opt.step()
            after=p.compute(ctx,query,state)[5]
            self.assertTrue(torch.equal(v[:,others],after[:,others]))
            self.assertFalse(torch.equal(v[:,k],after[:,k]))

    def test_reject_alias_and_stale_identity(self):
        p=fixture(3)
        p.select([1.],[0.],[0])
        p.predictor["2"].features=p.predictor["0"].features
        with self.assertRaises(ValueError):
            p.prepare_inference()
        p=fixture(3)
        p.select([1.],[0.],[0])
        with torch.no_grad():
            p.predictor["1"].readout[-1].bias.add_(1)
        with self.assertRaises(ValueError):
            p.gate()


if __name__=="__main__":
    unittest.main()
