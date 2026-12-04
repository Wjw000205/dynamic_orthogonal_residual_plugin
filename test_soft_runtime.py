import copy
import gzip
import json
import os
from pathlib import Path
import tempfile
import unittest

import torch

import gain_heads
from gain_runtime import Maps as HardMaps, digest
from soft_runtime import Maps, VERSION, load_predictor


def groups():
    q = torch.linalg.qr(torch.randn(8,8,dtype=torch.float64,
                                        generator=torch.Generator().manual_seed(723))).Q
    def group(cols,j,a):
        return dict(cols=cols,action=j,alpha=a,enabled=a>0)
    return dict(q=q.tolist(),groups=[group([0,2],2,.25),group([1,3,4,5,6,7],3,0.),
                    group(list(range(8,16)),1,1.),group(list(range(16,96)),5,.63)])


def closed():
    return dict(q=torch.eye(8).tolist(),groups=[dict(cols=list(range(96)),action=4,alpha=0.,enabled=False)])


class MapTests(unittest.TestCase):
    def test_raw_and_applied_in_a_rotated_frame(self):
        maps = Maps({"first":[groups(),closed()],"second":[closed(),groups()]},"cpu")
        x = torch.randn(5,2,7,96,dtype=torch.double,generator=torch.Generator().manual_seed(99))
        x[:,:,0] = 0.
        raw = maps.raw_coefficients(x)
        applied = maps.coefficients(x)
        torch.testing.assert_close(applied,raw*maps.alpha)
        torch.testing.assert_close(raw[:,0,1],x[:,1,4])
        self.assertEqual(int(applied[:,0,1].count_nonzero()),0)
        self.assertEqual(int(applied[:,1,0].count_nonzero()),0)
        self.assertEqual(int(maps.action[0,0,1]),0)
        self.assertEqual(int(maps.selected_action[0,0,1]),3)
        expected = torch.zeros_like(x[:,0,0])
        for g in groups()["groups"]:
            frame = maps.dct.clone()
            frame[:,:8] = frame[:,:8]@maps.q[0,0]
            q = frame[:,g["cols"]]
            pred = x[:,0,g["action"]]@maps.dct.T
            expected += g["alpha"]*((pred@q)@q.T)
        torch.testing.assert_close(maps.synthesize(applied)[:,0,0],expected,atol=2e-13,rtol=0.)

    def test_binary_reproduces_hard(self):
        plan = groups()
        for g in plan["groups"]:
            g["alpha"] = int(g["enabled"])
        p = {"binary":[plan,closed()]}
        x = torch.randn(2,2,7,96,dtype=torch.double,generator=torch.Generator().manual_seed(197))
        x[:,:,0] = 0
        torch.testing.assert_close(Maps(p,"cpu").coefficients(x),HardMaps(p,"cpu").coefficients(x),atol=0,rtol=0)

    def test_bad_plans_fail(self):
        for a in (-.1,1.1,float("nan"),float("inf"),True,None,0.):
            bad = groups()
            bad["groups"][0]["alpha"] = a
            with self.assertRaises(ValueError):
                Maps({"bad":[bad]},"cpu")
        for key,value in [("action",0),("cols",[0,0]),("enabled",False)]:
            bad = groups()
            bad["groups"][0][key] = value
            with self.assertRaises(ValueError):
                Maps({"bad":[bad]},"cpu")


class DeploymentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.old_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name)/"weights"
        cls.root.mkdir()
        gen = torch.Generator().manual_seed(4131)
        cls.x = torch.randn(4,336,21,generator=gen)
        cls.b = torch.randn(4,96,21,generator=gen)
        bundle,_ = gain_heads.fit(cls.x,cls.b,cls.b+.1*cls.x[:,-96:],2027)
        torch.save({k:bundle.pop(k) for k in ("mlp","tcn")},cls.root/"heads.pt")
        torch.save(bundle,cls.root.parent/"ridge.pt")
        cls.ids = [str(i) for i in range(21)]
        cls.meta = dict(version=VERSION,fold="example",channels=cls.ids,actions=list(gain_heads.NAMES),
                        heads_sha=digest(cls.root/"heads.pt"),ridge_sha=digest(cls.root.parent/"ridge.pt"),
                        plans={"soft":[groups()]*20+[closed()]})

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()
        torch.set_num_threads(cls.old_threads)

    def save(self,meta):
        (self.root/"plans.json.gz").write_bytes(gzip.compress(json.dumps(meta).encode()))

    def test_portable_load_schema_and_aux(self):
        self.save(self.meta)
        old = os.getcwd()
        try:
            os.chdir(self.tmp.name)
            p = load_predictor(self.root)
        finally:
            os.chdir(old)
        o = p.predict(self.x,self.b,self.ids,self.ids,True)
        plain = p.predict(self.x,self.b,self.ids,self.ids)
        torch.testing.assert_close(o["prediction"],plain,atol=0,rtol=0)
        torch.testing.assert_close(plain,o["base_prediction"]+o["component_predictions"].sum(1))
        torch.testing.assert_close(plain[:,:,-1],self.b.double()[:,:,-1],atol=0,rtol=0)
        self.assertGreater(float(o["raw_coefficients"][:,:,-1].abs().max()),0.)
        self.assertEqual(int(o["component_predictions"][:,:,:,20].count_nonzero()),0)
        self.assertEqual(int(o["active_K"][-1]),0)
        self.assertEqual(int(o["active_rank"][0]),90)
        scale = o["alpha"].gather(1,o["owner"])
        torch.testing.assert_close(o["raw_coefficients"]*scale.T,o["final_coefficients"])
        swap = p.predict(self.x.roll(1,2),self.b.flip(2),self.ids[-1:]+self.ids[:-1],self.ids[::-1],True)
        for k in ("prediction","base_prediction","component_predictions","raw_coefficients","final_coefficients"):
            torch.testing.assert_close(swap[k].flip(-1),o[k],atol=0,rtol=0)
        for k in ("owner","ranks","alpha","enabled","active_rank","K","active_K"):
            torch.testing.assert_close(swap[k].flip(0),o[k],atol=0,rtol=0)
        with self.assertRaises(ValueError):
            p.predict(self.x,self.b,self.ids,["0"]*21)

    def test_reject_mismatched_weights_versions_and_schema(self):
        for key,value in [("heads_sha","x"),("ridge_sha","y"),("version","gain-bank-v1"),
                          ("channels",["0"]*21),("actions",[])]:
            meta = copy.deepcopy(self.meta)
            meta[key] = value
            self.save(meta)
            with self.assertRaises(ValueError):
                load_predictor(self.root)


if __name__=="__main__":
    unittest.main()
