"""Synthetic FP64 checks of forward evidence, neural admission and delayed blending."""
import unittest

import numpy as np

from blend_policy import (DEFAULT,forward_block,rank_candidates,estimate_fraction,
                          split_high,replay,rematch)
from k_policy import layout


class BlendTest(unittest.TestCase):
    def test_targeted_review_cannot_promote_a_neural_challenger(self):
        from targeted_blend import review
        # Ridge is best early, neural is best later. Review must preserve incumbent ridge.
        d=np.zeros((4,1,7,96))
        d[:,:,1]=.4
        d[:2,:,5]=.1
        d[2:,:,5]=1.
        v=np.ones_like(d)
        v[:,:,0]=0
        data=dict(support=np.ones(4),low=d[...,:8,None]*np.eye(8),high=d[...,8:],
                  power_low=v[...,:8,None]*np.eye(8),power_high=v[...,8:])
        plan=dict(groups=[dict(cols=list(range(96)),action=1)])
        # Historical validation enters the early pool; keep it smaller than current p0,p1.
        data["support"]=np.array([5,5,5,5])
        prev=dict(data,support=np.array([1,0,1,0]))
        self.assertEqual(review(plan,data,[prev],0)["groups"][0]["action"],1)
        self.assertEqual(rematch(plan,data,[prev],0)["new"]["groups"][0]["action"],5)

    def test_neural_replaced_only_after_failed_forward_check(self):
        from targeted_blend import review
        d=np.zeros((4,1,7,96))
        d[:,:,1]=.4
        d[:2,:,5]=.9
        d[2:,:,5]=-.9
        v=np.ones_like(d)
        v[:,:,0]=0
        data=dict(support=np.ones(4),low=d[...,:8,None]*np.eye(8),high=d[...,8:],
                  power_low=v[...,:8,None]*np.eye(8),power_high=v[...,8:])
        plan=dict(groups=[dict(cols=list(range(96)),action=5)])
        data["support"]=np.array([5,5,5,5])
        prev=dict(data,support=np.array([1,0,1,0]))
        result=review(plan,data,[prev],0)["groups"][0]
        self.assertEqual(result["action"],1)
        self.assertEqual(result["original_action"],5)

    def test_forward_scale_uses_only_earlier_labels(self):
        # p0 and p1 imply a=.25, p2 implies a=1. p3 uses their combined .5.
        d=np.array([-.5,-.5,1.,-1.])[:,None,None]
        v=np.ones_like(d)
        actual,n=forward_block(d,v,np.ones(4))
        np.testing.assert_allclose(actual,(.25*1.75-.5*.5)/2,atol=1e-14)
        self.assertEqual(n,2)
        d[-1]=2
        later,_=forward_block(d,v,np.ones(4))
        np.testing.assert_allclose(later-actual,.75,atol=1e-14)
        _,n=forward_block(d,v,np.array([0.,0.,0.,1.]))
        self.assertEqual(n,0)

    def test_paired_screen_and_cold_fallback(self):
        x=np.zeros((3,7,3))
        x[:,1]=.2
        x[:,5,0]=[.5,.6,.7]       # consistent improvement
        x[:,5,1]=[.1,.9,.9]       # loses latest period
        x[:,5,2]=[2.,.1,.1]       # wins just one period
        fallback=np.zeros((7,3))
        fallback[3]=1
        a,r,u,ok,_,_=rank_candidates(x,np.ones(3),fallback)
        np.testing.assert_array_equal(a,[5,1,1])
        np.testing.assert_array_equal(r,[1]*3)
        np.testing.assert_array_equal(u,[5]*3)
        np.testing.assert_array_equal(ok[5],[True,False,False])
        for weights in ([1.,0.,0.],[0.,1.,1.]):
            np.testing.assert_array_equal(rank_candidates(x,np.array(weights),fallback)[0],r)
        np.testing.assert_array_equal(rank_candidates(x,np.zeros(3),fallback)[0],[3]*3)

    def test_fraction_matches_quadratic_and_cold_start(self):
        from blend_policy import live
        ticks=np.arange(481)
        prior=np.array([.3,.3,0.])
        action=np.array([1,6,0])
        rng=np.random.default_rng(102)
        c=rng.normal(.45,.6,size=(len(ticks),3))
        v=np.ones_like(c)
        w,b,n=estimate_fraction(ticks,prior,action,c,v)
        self.assertEqual(n,5)
        self.assertTrue(((w[:2]>0)&(w[:2]<1)).all())
        self.assertEqual(w[2],0.)
        u,_=live(ticks,prior,action,c,v)
        def loss(a):
            p=prior+a*(u-prior)
            return (p*p*v-2*p*c).mean(0)
        for f in np.linspace(0,1,101):
            self.assertTrue((loss(b)<=loss(f)+1e-13).all())
        np.testing.assert_allclose(w[:2],(5*b[:2]+4*DEFAULT)/9)
        for length in [0,96]:
            w,_,n=estimate_fraction(ticks[:length],prior,action,c[:length],v[:length])
            self.assertEqual(n,0)
            np.testing.assert_array_equal(w,[DEFAULT,DEFAULT,0.])

    def test_delayed_prefix_and_independent_high(self):
        t=split_high(dict(groups=[dict(cols=list(range(96)),action=1,alpha=.2,blend=.75)]))
        groups,owner=layout([t])
        self.assertEqual([len(g["cols"]) for g in groups],[32,64])
        groups[1]["blend"]=.4
        ticks=np.arange(230)
        raw=np.ones((230,1,96))
        y=raw.copy()
        y[...,32:]=-1
        w,_,_,_=replay([t],ticks,raw,y)
        np.testing.assert_allclose(w[:96],.2)
        self.assertGreater(w[-1,0],.2)
        self.assertLess(w[-1,1],.2)
        y[30:]*=-5
        changed=replay([t],ticks,raw,y)[0]
        np.testing.assert_array_equal(w[:126],changed[:126])
        self.assertEqual(owner[0,95],1)

    def test_missing_evidence_cannot_invent_neural_support(self):
        data=dict(support=np.zeros(4),low=np.zeros((4,1,7,8,8)),high=np.zeros((4,1,7,88)))
        data.update(power_low=data["low"],power_high=data["high"])
        plan=dict(groups=[dict(cols=list(range(96)),action=6)])
        result=rematch(plan,data,[],0)["new"]["groups"][0]
        self.assertEqual(result["action"],0)
        self.assertEqual(result["alpha"],0.)


if __name__=="__main__":
    unittest.main()
