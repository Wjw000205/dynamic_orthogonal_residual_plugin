import itertools
import unittest
import numpy as np

from cross_cuts import partition
from cross_geometry import distance
from soft_policy import optimum
from free_cuts import compile_plan,update


class GeometryTests(unittest.TestCase):
    def test_transition_can_cross_column_eight_in_both_directions(self):
        plans=[]
        for edges in ([0,1,2,3,5,10,19,96],[0,2,4,6,13,15,17,96]):
            groups=[dict(cols=list(range(a,b)),band="low" if j<4 else "high",action=1,alpha=.5)
                    for j,(a,b) in enumerate(zip(edges,edges[1:]))]
            plans.append(dict(q=np.eye(8),groups=groups))
        owner,choice,prior=compile_plan(plans)
        x=np.ones((3,2,7))
        w=update(np.array([0,95,96]),prior,choice,x,x)
        np.testing.assert_array_equal(w[:2],np.full((2,2,7),.5))
        self.assertEqual(w[2,0,owner[0,7]],.5)
        self.assertGreater(w[2,1,owner[1,10]],.5)
        np.testing.assert_array_equal(w[2,:,4:],np.full((2,3),.5))

    def test_interval_dp_matches_enumeration(self):
        rng=np.random.default_rng(1009)
        d=rng.normal(size=(5,8))
        v=rng.uniform(.01,2,size=d.shape)
        def score(edges):
            return sum(optimum(d[:,a:b].sum(1),v[:,a:b].sum(1))[1].max()
                       for a,b in zip(edges,edges[1:]))
        edges,gain=partition(d,v,4)
        best=max(score((0,*p,8)) for p in itertools.combinations(range(1,8),3))
        self.assertEqual(len(set(edges)),5)
        self.assertAlmostEqual(score(edges),best,places=12)
        self.assertAlmostEqual(gain,best,places=12)
        # Zero full-strength gain with positive energy still allows a profitable
        # half-strength update. Use exact zero energy to test an exact score tie.
        self.assertEqual(partition(d*0,v*0,4)[0],[0,1,2,3,8])

    def test_projector_comparison(self):
        q=np.linalg.qr(np.random.default_rng(51).normal(size=(4,4)))[0]
        def split(q):
            return np.stack([v@v.T for v in np.split(q,2,axis=1)])
        a=split(q)
        self.assertAlmostEqual(distance(a,split(q[:,[3,2,0,1]])),0.,places=12)
        self.assertGreater(distance(a,split(q[:,[0,2,1,3]])),.1)
        self.assertGreater(distance(a,np.eye(4)[None]),.1)
