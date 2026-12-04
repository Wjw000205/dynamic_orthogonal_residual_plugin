import copy
import tempfile
import unittest
from pathlib import Path
import torch
from torch.utils.data import TensorDataset
from component_v06 import ComponentPlugin
from evaluate_v04 import digest
from experiment import DEVICE
from partition_v06 import edits,fit_partition
from plugin import Plugin
from verify_v06 import fixture


class ComponentTests(unittest.TestCase):
    def test_absent_rotation_with_existing_momentum(self):
        from train_v06 import active_rotations
        p=fixture()
        opt=torch.optim.AdamW(p.rotations,lr=.001,weight_decay=.0001)
        for a in p.rotations: a.grad=torch.ones_like(a)
        opt.step()
        a=p.rotations[1]
        weight=a.detach().clone()
        state=copy.deepcopy(opt.state[a])
        self.assertEqual(active_rotations(p.rotations,[True,False,False,False,False],True),
                         [True,False,False,False,False])
        opt.step()
        self.assertTrue(a.grad is None and torch.equal(weight,a))
        self.assertTrue(all(torch.equal(v,opt.state[a][k]) for k,v in state.items()))

    def test_zero_readout_and_high_slot_on_public_path(self):
        src=Plugin.load("reports_v05/runs/2027/dct/SPACE_MATCHED.pt")
        p=ComponentPlugin.from_legacy(src,3,65)
        p.owner[p.owner==2]=64
        x=torch.randn(3,96,4);b=torch.randn(3,16,1)
        p.select([1.],[0.],[0])
        o=p(x,b)
        self.assertTrue(torch.equal(o["prediction"],b))
        self.assertEqual(o["components"].shape,(3,65,16,1))
        self.assertTrue(o["component_mask"][:,64].all())
        self.assertFalse(o["component_mask"][:,3:64].any())
        with tempfile.TemporaryDirectory() as td:
            cp=Path(td)/"selected.pt"
            p.save(cp)
            loaded=Plugin.load(cp,expected={"columns":src.meta["columns"]})
            self.assertEqual(p.dependency_id(),loaded.dependency_id())
            with self.assertRaises(ValueError): Plugin.load(cp,expected={"columns":["bad"]})

    def test_discovery_can_change_partition(self):
        # No trained job. With zero readout all raw risks tie and positive slot cost favors merging.
        torch.manual_seed(17)
        p=fixture().to(DEVICE)
        torch.nn.init.zeros_(p.predictor.readout[-1].weight)
        torch.nn.init.zeros_(p.predictor.readout[-1].bias)
        x=torch.randn(72,96,4);b=torch.zeros(72,16,1)
        ds=TensorDataset(x,b,b.clone(),torch.arange(len(x)))
        p.select([0.],[0.],[0])
        before=p.owner.clone()
        with self.assertRaises(ValueError): fit_partition(p,ds,"wrong")
        child,report=fit_partition(p,ds,digest(*ds.tensors))
        self.assertTrue(torch.equal(before,p.owner))
        self.assertTrue(torch.equal(child.union,p.union))
        self.assertEqual(child.stage,"GEOMETRY_READY_UNSELECTED")
        self.assertTrue(torch.unique(child.owner[0]).tolist()==[0])
        self.assertEqual(len(report["states"][0]["accepted"]),5)
        self.assertTrue(all(a["J"]>b["J"] for a,b in zip(report["states"][0]["accepted"],report["states"][0]["accepted"][1:])))
        plans=edits(((0,1,2,3),(4,5)),8)
        for valid in [((0,1),(2,3),(4,5)),((0,2,3),(1,),(4,5)),((0,2,3),(1,4,5)),((0,1,2,3,4,5),)]:
            self.assertIn(valid,plans)

    def test_entity_permutation_and_stale_selection(self):
        m=fixture().eval()
        x=torch.randn(3,96,4);b=torch.randn(3,16,1)
        m.select([1],[0],[0])
        ids=[2,0,3,1]
        old=m.prepare_inference()
        y=old(x,b,return_aux=False)
        torch.testing.assert_close(y,m(x[:,:,ids],b,channel_ids=ids,target_indices=[1],return_aux=False))
        altered=copy.deepcopy(m)
        altered.predictor.features[1]=torch.nn.ReLU()
        with self.assertRaises(ValueError): altered(x,b)
        m.owner[0,0]=7
        with self.assertRaises(ValueError):m(x,b)
        torch.testing.assert_close(y,old(x,b,return_aux=False))


if __name__=="__main__":
    unittest.main(verbosity=2)
