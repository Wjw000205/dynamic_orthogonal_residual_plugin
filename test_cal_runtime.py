"""Calibration metadata, scaling, orthogonality and portable checkpoint checks."""
import copy
import gzip
import json
import os
from pathlib import Path
import tempfile
import unittest

import torch

import gain_heads
from cal_runtime import FIELDS, Maps, VERSION, load_predictor
from gain_runtime import digest
from soft_runtime import Maps as SoftMaps


def plan(closed=False):
    gen = torch.Generator().manual_seed(1041)
    q = torch.linalg.qr(torch.randn(8,8,generator=gen,dtype=torch.float64)).Q
    def group(cols,j,old,factor):
        alpha = old*factor
        return dict(cols=cols,action=j,alpha_before=old,attenuation=factor,alpha=alpha,enabled=alpha>0,
                    uncertainty=.3,instability=.7,reversal=.25)
    groups = ([group(list(range(96)),3,.8,0.)] if closed else
              [group([0,2,3],2,.8,.5),group([1,4,5,6,7],4,.3,1.),
               group(list(range(8,20)),5,.6,0.),group(list(range(20,96)),6,1.,.9)])
    return dict(q=q.tolist(),groups=groups)


class UnitTests(unittest.TestCase):
    def test_consistency_and_masks(self):
        p = plan()
        legacy = copy.deepcopy(p)
        for g in legacy["groups"]:
            for name in FIELDS:
                del g[name]
        plans = {"cal":[p,plan(True)],"soft":[legacy,legacy]}
        old,new = SoftMaps(plans,"cpu"),Maps(plans,"cpu")
        x = torch.randn(7,2,7,96,generator=torch.Generator().manual_seed(81),dtype=torch.double)
        self.assertTrue(torch.equal(new.coefficients(x),old.coefficients(x)))
        self.assertTrue(torch.equal(new.raw_coefficients(x),old.raw_coefficients(x)))
        self.assertFalse(new.coefficients(x)[:,0,1].any())
        self.assertTrue(new.raw_coefficients(x)[:,0,1].any())
        with self.assertRaises(ValueError):
            Maps({"cal":[legacy]},"cpu")

    def test_invalid_strength_or_diagnostic(self):
        for key,value in [("alpha",.3),("attenuation",.3),("alpha_before",.2),("uncertainty",None),
                          ("instability",True),("reversal",float("nan")),("enabled",False)]:
            p = plan()
            p["groups"][0][key] = value
            with self.subTest(key=key),self.assertRaises(ValueError):
                Maps({"cal":[p]},"cpu")


class RuntimeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.prev = torch.get_num_threads()
        torch.set_num_threads(1)
        cls.temp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.temp.name)/"weights"
        cls.root.mkdir()
        gen = torch.Generator().manual_seed(51947)
        cls.x = torch.randn(4,336,21,generator=gen)
        cls.b = torch.randn(4,96,21,generator=gen)
        bundle,_ = gain_heads.fit(cls.x,cls.b,cls.b+.15*cls.x[:,-96:],2027)
        torch.save({k:bundle.pop(k) for k in ("mlp","tcn")},cls.root/"heads.pt")
        torch.save(bundle,cls.root.parent/"ridge.pt")
        cls.labels = [str(i) for i in range(21)]
        old = plan()
        for g in old["groups"]:
            for key in FIELDS:
                del g[key]
        cls.manifest = dict(version=VERSION,fold="test",channels=cls.labels,actions=list(gain_heads.NAMES),
            heads_sha=digest(cls.root/"heads.pt"),ridge_sha=digest(cls.root.parent/"ridge.pt"),
            plans={"cal":[plan()]*20+[plan(True)],"soft":[old]*21})

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()
        torch.set_num_threads(cls.prev)

    def save(self,m):
        (self.root/"plans.json.gz").write_bytes(gzip.compress(json.dumps(m).encode()))

    def test_portable_inference(self):
        self.save(self.manifest)
        cwd = os.getcwd()
        try:
            os.chdir(self.temp.name)
            model = load_predictor(self.root)
        finally:
            os.chdir(cwd)
        args = (self.x,self.b,self.labels,self.labels)
        out = model.predict(*args,True)
        torch.testing.assert_close(model.predict(*args),out["prediction"],atol=0.,rtol=0.)
        parts = out["component_predictions"]
        torch.testing.assert_close(out["prediction"],self.b.double()+parts.sum(1),atol=1e-12,rtol=0.)
        self.assertFalse(parts[:,:,:,20].any())
        self.assertTrue(torch.equal(out["prediction"][:,:,20],self.b.double()[:,:,20]))
        self.assertTrue(torch.equal(out["has_calibration"],out["ranks"]>0))
        self.assertTrue(torch.equal(out["alpha"],out["alpha_before"]*out["attenuation"]))
        for i in range(parts.size(1)):
            for j in range(i):
                self.assertLess(float((parts[:,i]*parts[:,j]).sum(1).abs().max()),1e-12)
        old = load_predictor(self.root,arm="soft").predict(*args,True)
        self.assertFalse(old["has_calibration"].any())

    def test_reorder(self):
        self.save(self.manifest)
        model = load_predictor(self.root)
        base = model.predict(self.x,self.b,self.labels,self.labels,True)
        result = model.predict(self.x.flip(2),self.b.roll(1,2),self.labels[::-1],
                               self.labels[-1:]+self.labels[:-1],True)
        for key in ("prediction","raw_coefficients","final_coefficients","component_predictions"):
            self.assertTrue(torch.equal(result[key],base[key].roll(1,-1)))
        for key in (*FIELDS,"has_calibration","alpha","ranks","owner"):
            self.assertTrue(torch.equal(result[key],base[key].roll(1,0)))
        with self.assertRaises(ValueError):
            model.predict(self.x,self.b,self.labels,["0"]*21)

    def test_wrong_package(self):
        for key,value in [("version","gain-soft-v2"),("heads_sha","0"),("ridge_sha","0"),("actions",[])]:
            self.save({**self.manifest,key:value})
            with self.subTest(key=key),self.assertRaises(ValueError):
                load_predictor(self.root)


if __name__=="__main__":
    unittest.main()
