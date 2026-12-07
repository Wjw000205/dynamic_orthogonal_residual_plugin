"""Continuous blend causal inference. Deterministic CPU FP64 geometry, FP32 neural experts."""
import copy
import gzip
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

import cross_heads
import blend_runtime
import online_policy
from gain_runtime import digest
from orthogonal_bands import cosine_basis


def slot(a, b, action, alpha, blend):
    return dict(cols=list(range(a,b)),action=action,alpha=alpha,blend=blend,online=(blend==0))


class Blend(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads=torch.get_num_threads()
        torch.set_num_threads(1)
        cls.tmp=tempfile.TemporaryDirectory()
        cls.folder=Path(cls.tmp.name)/"fold"/"2027"
        cls.folder.mkdir(parents=True)
        cls.ids=["cold","mixed","atomic"]
        rng=torch.Generator().manual_seed(831)
        cls.x=torch.randn(8,336,3,generator=rng)
        cls.b=torch.randn(8,96,3,generator=rng)
        cls.y=cls.b+.3*cls.x[:,-96:]
        weights,_=cross_heads.fit(cls.x,cls.b,cls.y,2027)
        torch.save({k:weights.pop(k) for k in ("mlp","tcn")}, cls.folder/"heads.pt")
        torch.save(weights, cls.folder.parent/"ridge.pt")
        plans=[dict(groups=[slot(0,96,2,.6,0.)]),
               dict(groups=[slot(0,3,0,0.,0.),slot(3,77,5,.7,0.),slot(77,96,1,0.,.25)]),
               dict(groups=[slot(i,i+1,6,.4,[1.,0.,.3][i%3]) for i in range(96)])]
        fixed=copy.deepcopy(plans)
        for target in fixed:
            for g in target["groups"]:
                g["blend"]=0.
        cls.manifest=dict(version=blend_runtime.VERSION,actions=list(cross_heads.NAMES),online_config=online_policy.CONFIG,
            task="example",fold="period",seed=2027,channels=cls.ids,history=336,start=1000,end=2000,
            base="frozen",heads_sha=digest(cls.folder/"heads.pt"),ridge_sha=digest(cls.folder.parent/"ridge.pt"),
            plans=dict(blend=plans,static=fixed))

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()
        torch.set_num_threads(cls.threads)

    def write(self,m):
        (self.folder/"plans.json.gz").write_bytes(gzip.compress(json.dumps(m).encode(),mtime=0))

    def setUp(self):
        self.write(self.manifest)
        self.net=blend_runtime.load_predictor(self.folder)

    def issue(self,t):
        return self.net.predict(t,self.x[0],self.b[0],self.ids,self.ids,True)

    def test_geometry_across_full_frame(self):
        z=self.issue(1000)
        self.assertEqual(z["K"].tolist(),[1,3,96])
        self.assertEqual(z["ranks"][1,:3].tolist(),[3,74,19])
        self.assertEqual(z["valid"].sum(1).tolist(),[1,3,96])
        parts=z["component_predictions"][0]
        torch.testing.assert_close(z["prediction"],z["base_prediction"]+parts.sum(0),atol=1e-12,rtol=0)
        u=cosine_basis(96)
        for c in range(3):
            inside=z["owner"][c][None]==torch.arange(96)[:,None]
            recovered=parts[:,:,c]@u
            expected=z["final_coefficients"][0,:,c][None]*inside
            torch.testing.assert_close(recovered,expected,atol=1e-12,rtol=0)
            gram=parts[:,:,c]@parts[:,:,c].T
            self.assertLess((gram-torch.diag(gram.diag())).abs().max().item(),1e-12)
        self.assertFalse(parts[0,:,1].any())
        self.assertFalse(parts[3:,:,1].any())

    def test_online_high_and_static_low(self):
        z=self.issue(1000)
        feedback=z["base_prediction"][0]+cosine_basis(96)@z["raw_coefficients"][0]
        with self.assertRaises(ValueError):
            self.net.settle(1000,feedback,self.ids,1095)
        self.assertEqual(self.issue(1095)["mass"],0.)
        self.net.settle(1000,feedback,self.ids,1096)
        after=self.issue(1096)
        self.assertAlmostEqual(after["mass"],1/96)
        frozen=after["blend"]==0
        torch.testing.assert_close(after["alpha"][frozen],z["alpha"][frozen],rtol=0,atol=0)
        self.assertFalse(z["enabled"][1,2])
        self.assertTrue(after["enabled"][1,2])
        torch.testing.assert_close(after["alpha"][1,77:],torch.full((19,),.25/385,dtype=torch.float64),atol=1e-12,rtol=0)
        torch.testing.assert_close(after["alpha"][2,::3],torch.full((32,),.4+.6/97,dtype=torch.float64),atol=1e-11,rtol=0)
        self.assertFalse(after["enabled"][1,0])
        with self.assertRaises(ValueError):
            self.net.settle(1000,feedback,self.ids,1097)

    def test_continuous_and_limits(self):
        initial=self.issue(1000)
        torch.testing.assert_close(initial["alpha"],initial["prior"],rtol=0,atol=0)
        y=initial["base_prediction"][0]+cosine_basis(96)@initial["raw_coefficients"][0]
        self.net.settle(1000,y,self.ids,1096)
        out=self.issue(1096)
        w=out["blend"]
        expected=(1-w)*out["prior"]+w*out["live_alpha"]
        torch.testing.assert_close(out["alpha"],expected,rtol=0,atol=1e-14)
        torch.testing.assert_close(out["alpha"][2,2::3],torch.full((32,),.4+.3*.6/97,dtype=torch.double),
                                   rtol=0,atol=1e-11)
        torch.testing.assert_close(out["final_coefficients"],out["raw_coefficients"]*out["alpha"].T)
        self.assertEqual(float(out["group_blend"][1,2]),.25)
        self.assertFalse(out["group_blend"][~out["valid"]].any())
        self.assertTrue((w==0).any() and (w==1).any() and ((w>0)&(w<1)).any())
        for v in [-.01,1.01,float("inf")]:
            m=copy.deepcopy(self.manifest)
            m["plans"]["blend"][1]["groups"][2]["blend"]=v
            self.write(m)
            with self.assertRaises(ValueError):
                blend_runtime.load_predictor(self.folder)

    def test_gaps_restore_and_reorder(self):
        self.issue(1000)
        self.issue(1001)
        self.net.skip(1001,1097)
        state=self.folder/"state.pt"
        self.net.save_state(state)
        q=blend_runtime.load_predictor(self.folder).load_state(state)
        ids=self.ids[::-1]
        self.net.settle(1000,self.y[0],self.ids,1384)
        q.settle(1000,self.y[0].flip(-1),ids,1384)
        a=self.issue(1384)
        b=q.predict(1384,self.x[:1],self.b[:1].flip(-1),self.ids,ids,True)
        self.assertAlmostEqual(a["mass"],.5/96)
        torch.testing.assert_close(a["prediction"],b["prediction"].flip(-1),rtol=0,atol=0)
        torch.testing.assert_close(a["alpha"],b["alpha"].flip(0),rtol=0,atol=0)
        with self.assertRaises(ValueError):
            blend_runtime.load_predictor(self.folder,"static").load_state(state)
        for tick in (1383,1384,2000):
            with self.assertRaises(ValueError):
                self.issue(tick)

    def test_static_no_feedback_storage(self):
        self.net=blend_runtime.load_predictor(self.folder,"static")
        z=self.issue(1100)
        self.assertFalse(self.net.tracks_feedback)
        self.assertFalse(self.net.pending)
        self.assertFalse(z["blend"].any())
        torch.testing.assert_close(z["alpha"],z["prior"])

    def test_reject_invalid_plans_and_schema(self):
        for change in [dict(version="cross-online-v1"),dict(history=96),dict(online_config={}),dict(heads_sha="bad")]:
            self.write(dict(self.manifest,**change))
            with self.assertRaises(ValueError):
                blend_runtime.load_predictor(self.folder)
        for change in [dict(cols=[]),dict(cols=[1,0,2]),dict(alpha=.1),dict(blend=.2),dict(blend=float("nan")),dict(blend=False),dict(action=-1),dict(alpha=np.nan)]:
            m=copy.deepcopy(self.manifest)
            m["plans"]["blend"][1]["groups"][0].update(change)
            self.write(m)
            with self.assertRaises(ValueError):
                blend_runtime.load_predictor(self.folder)
        with self.assertRaises(ValueError):
            self.net.predict(1000,self.x[0],self.b[0],self.ids,["mixed"]*3)


if __name__=="__main__":
    unittest.main()
