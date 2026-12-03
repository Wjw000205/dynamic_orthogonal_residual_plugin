import copy
import inspect
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import TensorDataset
from analysis_v02 import partition
from confirmation import preregister,select_frames,confirmed_bank,audit_stage_origins,Policy
from experiment import DEVICE,calibrate,install_geometry
from geometry import dictionary,Moments,solve
from plugin import Candidates,Direct,Plugin,context
from settings import Config
from study_v02 import tensor_hash,matching_width


class V02Checks(unittest.TestCase):
    def test_configuration(self):
        c=Config(hidden_dim=11,prototypes=2,rank_cap=2,full_horizon=8,dct_dim=5,bins=3,local_length=10)
        p=Plugin(12,[0],cfg=c)
        self.assertEqual(tuple(p.q.shape),(3,3,12,2))
        self.assertEqual(p.experts.conv[0].out_channels,11)
        self.assertEqual(p.experts.long[0].in_features,6)
        self.assertEqual(dictionary(12,cfg=c).shape,(12,5))
        self.assertEqual(matching_width(Config(),7,sum(v.numel() for v in Candidates().parameters())),124)
        op=np.repeat(np.eye(8)[None],3,0)
        q,info=solve(op,.1,cfg=replace(c,refine_steps=0))
        self.assertEqual(info["stop"],"step limit")
        self.assertEqual(sum(v.shape[1] for v in q),2)
        x=torch.randn(128,30,1)
        b=torch.randn(128,12,1)
        f=context(x,b,[0])
        p.fit_router(f)
        t=Plugin(12,[0],cfg=replace(c,ood_quantile=.5,min_support=100))
        t.fit_router(f)
        self.assertEqual(int(t.nproto),1)
        u=Plugin(12,[0],cfg=replace(c,ood_quantile=.5))
        u.fit_router(f)
        self.assertLess(float(u.cutoff),float(p.cutoff))
        with self.assertRaises(ValueError):
            Config(geometry_dtype="float16")

    def test_transaction(self):
        c=Config(min_support=2,prototypes=1)
        p=Plugin(8,[0],cfg=c).to(DEVICE).eval()
        x=torch.randn(32,10,1)
        b=torch.randn(32,8,1)
        o=torch.arange(32)
        with torch.no_grad():
            m=p.experts(x.to(DEVICE),b.to(DEVICE),[0]).cpu()
        ds=TensorDataset(x,b,b+m[:,0],o)
        before=tensor_hash(p.experts)
        banks,ridge,diagnostics=calibrate(p,ds,cfg=c)
        self.assertGreater(p.mask.sum(),0)
        first=p.q.clone()
        cal1=p.calibration
        banks2,ridge2,_=calibrate(p,ds,cfg=c)
        for k in banks:
            torch.testing.assert_close(banks[k],banks2[k])
        torch.testing.assert_close(first,p.q)
        torch.testing.assert_close(ridge,ridge2)
        with self.assertRaises(ValueError):
            install_geometry(p,[],c)
        torch.testing.assert_close(first,p.q)
        self.assertEqual(before,tensor_hash(p.experts))
        neg=Moments(8,cfg=c)
        neg.n=100
        neg.ops[:]=-np.eye(8)*100
        neg.energy=100
        low=Moments(8,cfg=c)
        install_geometry(p,[neg,low],c)
        self.assertFalse(p.mask.any())
        self.assertEqual(float(p.q.abs().sum()),0.)
        self.assertEqual(int(p.support[1]),0)
        self.assertFalse(p.calibration["banks"]["random_orth"].any())
        rng=np.random.default_rng(2027)
        def measured(cfg):
            a=Moments(8,cfg=cfg)
            a.n,a.energy=64,64
            a.ops[0]=np.eye(8)*.1
            z=Moments(8,cfg=cfg)
            z.n,z.energy=16,16
            z.ops[1]=np.eye(8)
            pp=Plugin(8,[0],cfg=cfg)
            _,_,dg=install_geometry(pp,[a,z],cfg)
            return pp,dg
        a,d1=measured(c)
        b,d2=measured(replace(c,pseudocount=0))
        self.assertNotEqual(d1[1]["omega"],d2[1]["omega"])
        b,_=measured(replace(c,penalty=1))
        self.assertFalse(b.mask.any())

    def test_entities(self):
        torch.manual_seed(2027)
        x=torch.randn(6,16,3)
        b=torch.randn(6,8,1)
        perm=[0,2,1]
        for view in ("anonymous","matched_anonymous","identity"):
            cfg=Config(cross_view=view)
            p=Plugin(8,[0],dict(columns=["target","a","b"]),cfg=cfg).eval()
            y=p.experts(x,b,[0])
            swapped=p.experts(x[:,:,perm],b,[0])
            reordered=p.experts(x[:,:,perm],b,[0],perm)
            torch.testing.assert_close(y,reordered)
            if view=="identity":
                self.assertGreater((y[:,2]-swapped[:,2]).abs().max(),1e-7)
            else:
                torch.testing.assert_close(y,swapped)
            direct=Direct(16,cfg,3).eval()
            torch.testing.assert_close(direct(x,b,[0]),direct(x[:,:,perm],b,[0],perm))
            perm2=[2,0,1]
            p.q[0,2,:,0]=1/8**.5
            p.mask[0,2,0]=True
            out=p(x,b)
            new=p(x[:,:,perm2],b,target_indices=[1],channel_ids=perm2)
            torch.testing.assert_close(out["prediction"],new["prediction"])
            torch.testing.assert_close(out["prediction"][:1],p(x[:1],b[:1])["prediction"])
            self.assertGreater(out["raw_correction"].abs().max(),0)
            p.mark_ready("fixture")
            p.select([0],[1],[0])
            off=p(x,b)
            for key in ("correction","components","coefficients"):
                self.assertFalse(off[key].any())
            self.assertTrue(off["raw_components"].any())
            self.assertTrue(torch.equal(b,p(x,b,return_aux=False)))
            self.assertNotIn("y_future",inspect.signature(p.forward).parameters)

    def test_pruned_prediction_and_schema(self):
        torch.manual_seed(9)
        cfg=Config(prototypes=2,min_support=2)
        meta=dict(columns=["a","b","c"],targets=["a"],target_indices=[0],H=8,L=16,
                  scale="standardized",scaler_mean=[0]*3,scaler_scale=[1]*3,checkpoint_hash="fixture")
        p=Plugin(8,[0],meta,cfg=cfg).eval()
        x,b=torch.randn(12,16,3),torch.randn(12,8,1)
        p.fit_router(context(x,b,[0],cfg))
        p.support.fill_(20)
        for j,k in [(0,0),(1,1),(2,2)]:
            p.mask[j,k,0]=True
            p.q[j,k,:,0]=1/8**.5
        p.mark_ready("fixture")
        p.select([1],[0],[0])
        full=p(x,b)
        torch.testing.assert_close(p(x,b,return_aux=False),full["prediction"])
        torch.testing.assert_close(p(x[:1],b[:1],return_aux=False),full["prediction"][:1])
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/"checkpoint.pt"
            p.save(path)
            restored=Plugin.load(path,expected=meta)(x,b)
            for key in ["prediction","raw_components","effective_ranks","state_id","support","routing_distance"]:
                torch.testing.assert_close(restored[key],full[key])
            with self.assertRaises(ValueError):
                Plugin.load(path,expected=dict(meta,columns=["b","a","c"]))
            with self.assertRaises(ValueError):
                Plugin.load(path,expected=dict(meta,scale="original"))

    def test_blocks_confirmation(self):
        o=np.arange(625)
        ids,valid=partition(o,0,720,96,96)
        self.assertEqual(valid.sum(),7)
        self.assertEqual(select_frames(None,[],[],[],[])["status"],"BLOCKED_INSUFFICIENT_CALIBRATION")
        ranges={s:(i*100,(i+1)*100) for i,s in enumerate(["P_fit","S_stop","G_discover","G_confirm","final_test"])}
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/"policy.json"
            from confirmation import USAGE
            usage={k:[] for k in USAGE}
            lock=preregister(path,Policy(10),ranges,10,usage)
            origins={k:np.arange(a,b,10) for k,(a,b) in ranges.items()}
            self.assertEqual(audit_stage_origins(lock,origins)["status"],"OK")
            with self.assertRaises(ValueError):
                audit_stage_origins(lock,origins,observed_development=(320,390))
            mixed=np.arange(24).reshape(3,2,4)
            result,status=confirmed_bank(mixed,dict(root="zero",status="INSUFFICIENT_BLOCK_SUPPORT",choices={1:dict(use="child")}))
            np.testing.assert_array_equal(result[1],mixed[1])
            self.assertFalse(result[0].any())
            self.assertEqual(status,"INSUFFICIENT_BLOCK_SUPPORT")
            o=np.arange(300,400,10)
            g=np.ones(len(o))
            self.assertEqual(select_frames(lock,o,o*0+1,g,g)["choices"]["1"]["use"],"parent")
            self.assertEqual(select_frames(lock,o,o*0+1,g,2*g)["choices"]["1"]["use"],"child")
            with self.assertRaises(ValueError):
                select_frames(lock,o+100,o*0,g,g)
            with self.assertRaises(ValueError):
                preregister(path,Policy(12),ranges,10)

if __name__=="__main__":
    torch.set_num_threads(1)
    unittest.main(verbosity=2)
