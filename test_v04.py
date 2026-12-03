"""Snapshot contract tests on archived weights. Fixtures make no optimizer updates."""
import copy
from pathlib import Path
import unittest
from unittest.mock import patch
import numpy as np
import torch

from plugin import Plugin
from factorial_v02 import generate
from inference_v04 import PreparedPlugin


class SnapshotTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folder=Path("reports_v04/synthetic/2027")
        cls.ds=generate(4,2027,"core")[0]
        cls.x,cls.b,_,_=cls.ds["test"][0].tensors

    def bound(self,decoder="scalar",method="K1_multi"):
        return Plugin.load(self.folder/decoder/(method+".pt"))

    def check_paths(self,p):
        s=p.prepare_inference()
        for aux in (True,False):
            a=p(self.x[:12],self.b[:12],return_aux=aux)
            b=s(self.x[:12],self.b[:12],return_aux=aux)
            if aux:
                for k,v in a.items():
                    if torch.is_tensor(v):
                        torch.testing.assert_close(v,b[k],atol=0,rtol=0)
                    else:
                        self.assertEqual(v,b[k])
            else:
                torch.testing.assert_close(a,b,atol=0,rtol=0)
        return s

    def test_strict_binding_admission(self):
        for stage in ("UNFITTED","GEOMETRY_READY_UNSELECTED","LEGACY_REPLAY_UNBOUND"):
            p=self.bound()
            p.stage=stage
            with self.assertRaises(ValueError):
                p.prepare_inference()
        for key in ("candidate","router","q","mask","schema","selection","decoder","partial_train","dtype"):
            p=self.bound("dct")
            with torch.no_grad():
                if key=="candidate": next(p.experts.parameters()).add_(.1)
                elif key=="router": p.cutoff.add_(1)
                elif key=="q": p.q.add_(.1)
                elif key=="mask": p.mask.logical_not_()
                elif key=="schema": p.meta["columns"].reverse()
                elif key=="selection": p.selection["n"]+=1
                elif key=="decoder": p.experts.decoder_kind="scalar"
                elif key=="partial_train": p.experts.heads[0].train()
                else: p.double()
            with self.assertRaises(ValueError,msg=key):
                p.prepare_inference()

    def test_hash_count_and_copy_isolation(self):
        p=self.bound("dct")
        calls=[]
        original=Plugin.dependency_id
        def counted(model):
            calls.append(1)
            return original(model)
        with patch.object(Plugin,"dependency_id",counted):
            s=self.check_paths(p)
            self.assertGreaterEqual(len(calls),4)
            calls.clear()
            expected=s(self.x[:12],self.b[:12])
            for aux in (True,False,True):
                s(self.x[:12],self.b[:12],return_aux=aux)
            self.assertEqual(len(calls),0)
            s.audit_validate()
            self.assertEqual(len(calls),1)
            p(self.x[:12],self.b[:12])
            self.assertEqual(len(calls),2)
        identity=s.snapshot_id
        for v in s.state_dict().values(): v.zero_()
        meta=s.metadata
        meta["selection_id"]="edited"
        expected["channel_identity_mapping"].clear()
        p.q.zero_()
        p.mean.fill_(5.)
        with torch.no_grad(): next(p.experts.parameters()).zero_()
        p.mark_ready("changed")
        self.assertFalse(p.gate())
        self.assertEqual(s.snapshot_id,identity)
        self.assertTrue(s.audit_validate())
        z=s(self.x[:12],self.b[:12])
        self.assertTrue(z["channel_identity_mapping"])
        torch.testing.assert_close(z["prediction"],expected["prediction"],atol=0,rtol=0)

    def test_forbidden_api_and_parent(self):
        p=self.bound()
        s=p.prepare_inference()
        parent=torch.nn.ModuleDict({"snapshot":s})
        for fn in (s.train,lambda:s.to("cpu"),s.double,lambda:s.load_state_dict({}),
                   lambda:parent.load_state_dict(parent.state_dict()),parent.train,parent.float,
                   lambda:s.mark_ready("changed"),lambda:setattr(s,"config",{})):
            with self.assertRaises(RuntimeError):
                fn()
        with torch.autocast("cpu",dtype=torch.bfloat16),self.assertRaises(ValueError):
            s(self.x[:2],self.b[:2])
        with self.assertRaises(ValueError):
            s(self.x[:2].half(),self.b[:2])
        self.assertTrue(s.audit_validate())

    def test_science_paths_and_fallback_fixtures(self):
        for decoder in ("scalar","dct"):
            for method in ("K1_multi","K1_routed_cross","K1_global_cross"):
                self.check_paths(self.bound(decoder,method))
        for case in ("ood","low","zero","off"):
            p=self.bound()
            if case=="ood": p.cutoff.fill_(-1)
            if case=="low": p.support[1:].zero_(); p.cutoff.fill_(1e20)
            if case=="zero": p.mask.zero_(); p.q.zero_()
            p.mark_ready("explicit_implementation_fixture_"+case)
            # Fabricated selection scores belong solely to these API unit tests.
            p.select([1.],[1. if case=="off" else .5],[0])
            s=self.check_paths(p)
            out=s(self.x[:12],self.b[:12])
            if case in ("ood","low"):
                self.assertTrue((out["state_id"]==0).all())
                self.assertTrue(out["trigger_ood" if case=="ood" else "trigger_low_support"].all())
            elif case=="zero":
                self.assertFalse(out["effective_ranks"].any())
            else:
                self.assertFalse(out["components"].any())
                self.assertFalse(out["geometry_columns"].any())
                self.assertTrue(out["raw_components"].any())
                self.assertTrue(out["raw_geometry_columns"].any())
                self.assertTrue(torch.equal(out["prediction"],self.b[:12]))


if __name__=="__main__":
    unittest.main(verbosity=2)
