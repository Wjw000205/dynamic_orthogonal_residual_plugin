import json
from pathlib import Path
import tempfile
import unittest

import torch

from adaptive_experts import ExpertBank
from adaptive_runtime import load_predictor
from oci_runtime import BANK_VERSION, Model, ModelSpec, file_sha


class Deploy(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(91)
        torch.set_num_threads(1)
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.anchor = self.root/"anchor.pt"
        self.bank = self.root/"bank.pt"
        self.channels,self.targets = ("a","b","c"),("c","a")
        tensors = dict(union=torch.linalg.qr(torch.randn(1,12,3)).Q, owner=torch.tensor([[0,1,1]]),
                       mean=torch.zeros(20), std=torch.ones(20), centers=torch.empty(0,20))
        meta = dict(channels=self.channels,targets=self.targets,scale="unit",indices=(2,0),context_window=None)
        torch.save(dict(version=BANK_VERSION,tensors=tensors,meta=meta),self.bank)
        spec = ModelSpec(self.channels,self.targets,12,1,file_sha(self.bank),"unit","initial",width=8)
        Model(spec).save(self.anchor,{})
        paths = dict(anchor=file_sha(self.anchor),bank=file_sha(self.bank))
        heads = {}
        for name in ("private","tcn_pair"):
            args = dict(kind=name,slots=2,width=8,states=1,budget=300)
            head = ExpertBank(**args)
            for p in head.parameters():
                torch.nn.init.normal_(p,std=.16)
            path = self.root/(name+".pt")
            torch.save(dict(version="fixed-bank-experts-1",name=name,args=args,state=head.state_dict(),inputs=paths),path)
            heads[name]=file_sha(path)
        plans = {}
        for key,a,b in (("adaptive_match",True,True),("adaptive_match_gate",True,False),("off",False,False)):
            groups = {"0":dict(expert="private",enabled=a),"1":dict(expert="tcn_pair",enabled=b)}
            entry = dict(grouping="owner",groups=groups)
            plans[key]=dict(name="adaptive_match",gated=not b,fallback="union",states={"0":entry})
        manifest = dict(version="adaptive-fixed-bank-1",**paths,heads=heads,policies=plans)
        (self.root/"plans.json").write_text(json.dumps(manifest),encoding="utf8")
        self.x,self.b = torch.randn(4,23,3),torch.randn(4,12,2)

    def load(self,name):
        return load_predictor(self.root,self.anchor,self.bank,name)

    def test_mixed_groups_and_target_order(self):
        p = self.load("adaptive_match")
        r = p.predict(self.x,self.b,self.channels,self.targets,True)
        s = p.predict(self.x[:,:,[1,2,0]],self.b.flip(-1),("b","c","a"),("a","c"),True)
        self.assertEqual(r["active_K"].tolist(),[2]*4)
        self.assertEqual(r["experts"][0],["private","tcn_pair"])
        torch.testing.assert_close(r["prediction"],self.b+r["component_predictions"].sum(1))
        for k in ("prediction","component_predictions","final_coefficients"):
            torch.testing.assert_close(r[k],s[k].flip(-1))
        with self.assertRaises(ValueError):
            p.predict(self.x,self.b,("c","a","a"),self.targets)

    def test_partial_and_full_disable(self):
        p = self.load("adaptive_match_gate")
        r = p.predict(self.x,self.b,self.channels,self.targets,True)
        self.assertEqual(r["K"].tolist(),[2]*4)
        self.assertEqual(r["active_K"].tolist(),[1]*4)
        self.assertGreater(r["component_predictions"][:,0].abs().max().item(),0)
        self.assertFalse(r["component_predictions"][:,1].any())
        off = self.load("off")
        self.assertFalse(off.heads)
        out = off.predict(self.x,self.b,self.channels,self.targets,True)
        self.assertFalse(out["active_K"].any())
        self.assertTrue(torch.equal(out["prediction"],self.b))

    def test_identity_mismatch(self):
        with self.assertRaisesRegex(ValueError,"SHA"):
            load_predictor(self.root,self.bank,self.anchor)
        (self.root/"private.pt").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError,"SHA"):
            self.load("adaptive_match_gate")

    def test_unknown_policy_version(self):
        path = self.root/"plans.json"
        path.write_text(json.dumps(dict(version="unknown")),encoding="utf8")
        with self.assertRaisesRegex(ValueError,"version"):
            self.load("adaptive_match")


if __name__=="__main__":
    unittest.main()
