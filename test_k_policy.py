"""Deterministic FP64 checks of selection, temporal separation and executed updates."""
import itertools
import unittest

import numpy as np

from k_policy import (H,LEFT,RIGHT,partition,periods,interval_scores,structures,
                      gate,layout,replay,sums)
from soft_policy import optimum


class PolicyTest(unittest.TestCase):
    def test_persistence_uses_interior_history_and_allows_drift(self):
        from persistent_k import support
        np.testing.assert_array_equal(support([]),np.ones(H+1))
        s=support([[0,7,33,H],[0,9,34,H],[0,44,H]])
        self.assertAlmostEqual(s[8],2/3)
        self.assertAlmostEqual(s[33],2/3)
        self.assertAlmostEqual(s[44],1/3)
        self.assertEqual(s[1],0.)
        self.assertEqual(s[H-1],0.)
        self.assertEqual(s[H],1.)

    def test_no_required_cut_or_group_count(self):
        rank=RIGHT-LEFT
        self.assertEqual(partition(np.zeros(len(rank))),[0,H])
        self.assertEqual(partition((rank==1).astype(float)),list(range(H+1)))
        edges=[0,5,21,76,96]
        scores=np.zeros(len(rank))
        for a,b in zip(edges,edges[1:]):
            scores[(LEFT==a)&(RIGHT==b)]=1
        self.assertEqual(partition(scores,.1),edges)
        self.assertEqual(partition(scores,5.),[0,H])
        self.assertEqual(len(partition(scores,0.,7)),8)

    def test_exact_dp_against_small_exhaustive_search(self):
        rng=np.random.default_rng(928)
        score=np.full(len(LEFT),-1e6)
        allowed=[0,3,9,11,52,79,96]
        valid=np.isin(LEFT,allowed)&np.isin(RIGHT,allowed)
        score[valid]=rng.normal(size=valid.sum())
        vals=dict(zip(zip(LEFT,RIGHT),score))
        for k in [None,2,4]:
            options=([0,*c,H] for n in range(6) for c in itertools.combinations(allowed[1:-1],n)
                     if k is None or n==k-1)
            best=max(options,key=lambda x:sum(vals[a,b]-.07 for a,b in zip(x,x[1:])))
            self.assertEqual(partition(score,.07,k),best)

    def test_period_holdout_really_excludes_each_period(self):
        rng=np.random.default_rng(19)
        d=rng.normal(size=(4,2,H))
        v=rng.uniform(.1,1.,size=d.shape)
        w=np.array([1.,5.,3.,2.])
        robust,mean,_,_=interval_scores(d,v,w)
        expected=[]
        for i in range(len(w)):
            keep=np.arange(len(w))!=i
            dd,vv=sums(d),sums(v)
            a,_=optimum(np.average(dd[keep],axis=0,weights=w[keep]),np.average(vv[keep],axis=0,weights=w[keep]))
            expected.append(a*(dd[i]+(1-a)*vv[i]))
        np.testing.assert_allclose(mean,np.average(expected,axis=0,weights=w),atol=2e-12)
        self.assertTrue(np.all(robust<=mean))
        self.assertGreater(np.max(mean-robust),.01)

    def test_gate_labels_do_not_select_cuts_or_experts(self):
        rng=np.random.default_rng(41)
        d=rng.normal(size=(4,1,7,H))
        v=np.ones_like(d)
        d[:,:,0]=v[:,:,0]=0
        record=dict(support=np.ones(4),low=d[...,:8,None]*np.eye(8),high=d[...,8:].copy(),
                    power_low=v[...,:8,None]*np.eye(8),power_high=v[...,8:].copy())
        before=structures(record,[],0)
        record["high"][2:]*=-100
        after=structures(record,[],0)
        for name,plan in before.items():
            key=lambda p:[(g["cols"],g["action"],g["gate_prior"]) for g in p["groups"]]
            self.assertEqual(key(plan),key(after[name]))
            self.assertEqual(sum(len(g["cols"]) for g in plan["groups"]),H)
        record["support"][:]=0
        empty=structures(record,[],0)["adaptive"]["groups"]
        self.assertEqual([(g["action"],g["alpha"]) for g in empty],[(0,0.)])
        record["support"][:]=5
        self.assertAlmostEqual(periods(record,[record]*3,0)[2][2:].sum(),5.)

    def test_independent_gate_and_unsupported_fallback(self):
        t=np.arange(480)
        p=np.array([.2,.5,0.])
        j=np.array([1,6,0])
        c=np.ones((len(t),3))
        c[:,1]=np.where(t%192<96,1.,0.)
        use,_=gate(t,p,j,c,np.ones_like(c))
        np.testing.assert_array_equal(use,[True,False,False])
        use,_=gate(t[:97],p,j,c[:97],np.ones_like(c[:97]))
        self.assertFalse(use.any())

    def test_highest_column_can_update_and_no_future_leak(self):
        plans=[dict(groups=[dict(cols=list(range(95)),alpha=.3,action=1,online=False),
                            dict(cols=[95],alpha=.1,action=5,online=True)])]
        t=np.arange(200)
        x=np.ones((len(t),1,H))
        w,_,_=replay(plans,t,x,x)
        np.testing.assert_array_equal(w[:,0],np.full(len(t),.3))
        np.testing.assert_array_equal(w[:96,1],np.full(96,.1))
        self.assertGreater(w[96,1],.1)
        y=x.copy()
        y[5:]*=-1
        z,_,_=replay(plans,t,x,y)
        np.testing.assert_array_equal(z[:101],w[:101])
        with self.assertRaises(ValueError):
            layout([dict(groups=[dict(cols=[0,0])])])


if __name__=="__main__":
    unittest.main()
