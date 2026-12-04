"""Deterministic, synthetic-only tests of the production event clock and replay."""
import copy
import gzip
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

import gain_heads
import online_policy
from gain_runtime import digest
from online_runtime import ONLINE, VERSION, load_predictor
from test_cal_runtime import plan


class StreamTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.previous = torch.get_num_threads()
        torch.set_num_threads(1)
        cls.temp = tempfile.TemporaryDirectory()
        cls.folder = Path(cls.temp.name)/"seed"
        cls.folder.mkdir()
        g = torch.Generator().manual_seed(2157)
        cls.x = torch.randn(4,336,21,generator=g)
        cls.b = torch.randn(4,96,21,generator=g)
        bundle,_ = gain_heads.fit(cls.x,cls.b,cls.b+.2*cls.x[:,-96:],2028)
        torch.save({k:bundle.pop(k) for k in ("mlp","tcn")},cls.folder/"heads.pt")
        torch.save(bundle,cls.folder.parent/"ridge.pt")
        cls.ids = list(map(str,range(21)))
        p = plan()
        p["groups"][1]["action"] = 5
        cls.manifest = dict(version=VERSION,fold="2025-02",channels=cls.ids,
            actions=list(gain_heads.NAMES),online_config=online_policy.CONFIG,
            heads_sha=digest(cls.folder/"heads.pt"),ridge_sha=digest(cls.folder.parent/"ridge.pt"),
            plans={source:[p]*21 for source,_ in ONLINE.values()})
        cls.t = int(np.datetime64("2025-02-01T00:00:00").astype("int64"))//600

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()
        torch.set_num_threads(cls.previous)

    def save(self,manifest):
        (self.folder/"plans.json.gz").write_bytes(gzip.compress(json.dumps(manifest).encode(),mtime=0))

    def setUp(self):
        self.save(self.manifest)
        self.model = load_predictor(self.folder)

    def issue(self,t,model=None,i=0):
        return (model or self.model).predict(t,self.x[i],self.b[i],self.ids,self.ids,True)

    def test_causality(self):
        t,p = self.t,self.model
        with self.assertRaises(ValueError):
            self.issue(t-1)
        self.issue(t)
        with self.assertRaises(ValueError):
            p.settle(t,self.b[0],self.ids,t+95)
        self.assertEqual(self.issue(t+95)["mass"],0.)
        with self.assertRaises(ValueError):
            p.settle(t,self.b[0,:95],self.ids,t+96)
        p.settle(t,self.b[0],self.ids,t+96)
        with self.assertRaises(ValueError):
            self.issue(t+95)
        self.assertEqual(self.issue(t+96)["mass"],1/96)
        with self.assertRaises(ValueError):
            p.settle(t,self.b[0],self.ids,t+97)
        with self.assertRaises(ValueError):
            self.issue(t+96)
        self.issue(t+220)
        with self.assertRaises(ValueError):
            p.settle(t+95,self.b[1],self.ids,t+191)
        with self.assertRaises(ValueError):
            self.issue(t+28*144)

    def test_direct_weighted_projection(self):
        t,p = self.t,self.model
        inputs = [self.issue(t+i,i=i) for i in range(3)]
        for first in inputs:
            torch.testing.assert_close(first["alpha"],first["prior"])
        # Two complete labels arrive together, one 289 ticks late. Drop the middle window.
        now = t+96+289
        p.settle(t+2,self.b[2]+self.x[2,:96],self.ids,now)
        p.skip(t+1,now)
        p.settle(t,self.b[0]+self.x[0,:96],self.ids,now)
        out = self.issue(now)
        expected = out["prior"].clone()
        cross,power = torch.zeros(2,21,8,dtype=torch.double)
        mass = 0.
        for i in (0,2):
            w = 2.**(-(now-t-i-96)/288)/96
            mass += w
            e = (self.b[i]+self.x[i,:96]).double()-self.b[i].double()
            target = (e.T[:,None]@p.low_basis)[:,0]
            raw = inputs[i]["raw_coefficients"][0,:8].T
            for cols in ([0,2,3],[1,4,5,6,7]):
                cross[:,cols] += w*(target[:,cols]*raw[:,cols]).sum(1,keepdim=True)
                power[:,cols] += w*raw[:,cols].square().sum(1,keepdim=True)
        self.assertAlmostEqual(out["mass"],mass,places=15)
        for key,value in (("cross",cross),("power",power)):
            torch.testing.assert_close(out[key],value,atol=1e-13,rtol=0.)
        for cols,horizons in (([0,2,3],4),([1,4,5,6,7],1)):
            live = (cross[:,cols]/power[:,cols]).clamp(0.,1.)
            expected[:,cols] += mass/(mass+horizons)*(live-expected[:,cols])
        torch.testing.assert_close(out["alpha"],expected,atol=1e-12,rtol=0.)
        torch.testing.assert_close(out["prediction"],out["base_prediction"]+
                                   out["component_predictions"].sum(1),atol=1e-12,rtol=0.)
        self.assertFalse(p.pending.keys()-{now})

    def test_resume_and_reorder(self):
        t,p = self.t,self.model
        self.issue(t)
        self.issue(t+1)
        p.settle(t,self.b[0],self.ids,t+96)
        state = self.folder/"state.pt"
        p.save_state(state)
        q = load_predictor(self.folder).load_state(state)
        with self.assertRaises(ValueError):
            load_predictor(self.folder,"slow").load_state(state)
        with self.assertRaises(ValueError):
            p.load_state(state)
        ids = self.ids[-2:]+self.ids[:-2]
        p.settle(t+1,self.b[:1],self.ids,t+97)
        q.settle(t+1,self.b[:1].roll(2,2),ids,t+97)
        a = self.issue(t+97,p)
        b = q.predict(t+97,self.x[:1].flip(2),self.b[:1].roll(2,2),self.ids[::-1],ids,True)
        for key in ("prediction","component_predictions","raw_coefficients","final_coefficients"):
            self.assertTrue(torch.equal(a[key].roll(2,-1),b[key]))
        for key in ("owner","prior","alpha","cross","power"):
            self.assertTrue(torch.equal(a[key].roll(2,0),b[key]))

    def test_arms_static_high_and_input_validation(self):
        static = self.issue(self.t,load_predictor(self.folder,"cal"))
        for arm in ONLINE:
            p = load_predictor(self.folder,arm)
            cold = self.issue(self.t,p)
            self.assertTrue(torch.equal(cold["prediction"],static["prediction"]))
            p.settle(self.t,self.b[0],self.ids,self.t+96)
            live = self.issue(self.t+96,p)
            self.assertFalse(torch.equal(live["alpha"][:,:8],cold["alpha"][:,:8]))
            self.assertTrue(torch.equal(live["final_coefficients"][:,8:],cold["final_coefficients"][:,8:]))
        with self.assertRaises(ValueError):
            self.model.predict(self.t,self.x[0],self.b[0],self.ids,["0"]*21)
        with self.assertRaises(ValueError):
            self.issue(float(self.t))
        with self.assertRaises(ValueError):
            self.model.predict(self.t,self.x,self.b,self.ids,self.ids)

    def test_metadata(self):
        for field,value in (("version","gain-cal-v3"),("online_config",{"bad":1}),("heads_sha","0")):
            self.save({**self.manifest,field:value})
            with self.assertRaises(ValueError):
                load_predictor(self.folder)
        m = copy.deepcopy(self.manifest)
        m["plans"]["cal"][0]["groups"] = plan(True)["groups"]
        self.save(m)
        with self.assertRaises(ValueError):
            load_predictor(self.folder)


if __name__=="__main__":
    unittest.main()
