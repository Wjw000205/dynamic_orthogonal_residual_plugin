"""Numerical checks for period scores, dynamic ownership and executed corrections."""
import copy
import unittest

import numpy as np
import torch

from gain_policy import change, make_plan, moments, robust
from gain_runtime import Maps, order


class PolicyTests(unittest.TestCase):
    def setUp(self):
        low = np.zeros((4,7,8,8))
        high = np.zeros((4,7,88))
        # Negative gains in the unused directions make the rank optimum identifiable.
        low[:,1:] = -np.eye(8)
        low[:,1] = np.diag([2.,2.,-1.,-1.,-1.,-1.,-1.,-1.])
        low[:,5,2,2] = 1.
        high[:,6,[0,2]] = .5
        high[:,3,1] = .2
        # Held-out evidence can change gates, with no effect on assignments.
        low[-1,5,2,2] = -.1
        high[0:2,3,1] = -.01
        self.periods = low,high
        self.plan = make_plan(*robust(low[:3],high[:3]),self.periods)

    def test_period_operator_matches_arbitrary_projected_risk(self):
        rng = torch.Generator().manual_seed(710)
        a = torch.randn(13,2,96,dtype=torch.float64,generator=rng)
        p = torch.randn(13,2,7,96,dtype=torch.float64,generator=rng)
        d,h = moments(a,p)
        q = torch.linalg.qr(torch.randn(8,3,dtype=a.dtype,generator=rng)).Q
        proj = p[...,:8]@q@q.T
        direct = ((2*a[...,None,:8]-proj)*proj).sum(-1).mean(0)/96
        torch.testing.assert_close((q.T@d@q).diagonal(dim1=-2,dim2=-1).sum(-1),direct)
        torch.testing.assert_close(h,((2*a[...,None,8:]-p[...,8:])*p[...,8:]).mean(0)/96)
        with self.assertRaises(ValueError):
            moments(a[:0],p[:0])

    def test_merged_ranks_and_independent_gates(self):
        groups = {g["action"]:g for g in self.plan["groups"] if g["action"]}
        self.assertEqual({j:len(g["cols"]) for j,g in groups.items()},{1:2,5:1,6:2,3:1})
        self.assertEqual({j for j,g in groups.items() if g["enabled"]},{1,6})
        self.assertEqual(groups[6]["cols"],[8,10])
        raw = change(self.plan,gate=False)
        self.assertEqual(sum(g["enabled"] for g in raw["groups"]),4)
        self.assertFalse(groups[5]["enabled"])
        low,high = self.periods
        low[-1]=0.
        high[-1]=0.
        closed = make_plan(*robust(low[:3],high[:3]),self.periods)
        self.assertFalse(any(g["enabled"] for g in closed["groups"]))
        self.assertEqual(closed["q"],self.plan["q"])
        self.assertEqual([(g["cols"],g["action"]) for g in closed["groups"]],
                         [(g["cols"],g["action"]) for g in self.plan["groups"]])

    def test_decomposition_and_full_disable(self):
        closed = change(change(self.plan,bands="low"),bands="high")
        maps = Maps({name:[p] for name,p in {
            "both":self.plan,"low":change(self.plan,bands="low"),
            "high":change(self.plan,bands="high"),"off":closed}.items()},"cpu")
        rng = torch.Generator().manual_seed(148)
        predictions = torch.randn(5,1,7,96,dtype=torch.float64,generator=rng)
        predictions[:,:,0] = 0
        coefs = maps.coefficients(predictions)
        both,low,high,off = maps.synthesize(coefs).unbind(1)
        torch.testing.assert_close(both,low+high,atol=1e-12,rtol=0)
        self.assertLess(float((low*high).sum(-1).abs().max()),1e-12)
        self.assertEqual(int(off.count_nonzero()),0)
        truth = predictions[:,:,1]
        expected = (truth@maps.dct.T)[:,None].expand_as(coefs)
        torch.testing.assert_close(maps.synthesize(maps.rotate_target(truth)),expected,atol=1e-12,rtol=0)

    def test_reject_corrupted_groups_and_schema(self):
        for field,value in (("action",8),("enabled",1),("cols",[1,1])):
            plan = copy.deepcopy(self.plan)
            plan["groups"][0][field] = value
            with self.assertRaises(ValueError):
                Maps({"bad":[plan]},"cpu")
        plan = copy.deepcopy(self.plan)
        plan["q"][0] = [0.]*8
        with self.assertRaises(ValueError):
            Maps({"bad":[plan]},"cpu")
        for ids in [["a"],["b","b"],["a","c"]]:
            with self.assertRaises(ValueError):
                order(["a","b"],ids)

    def test_risk_penalty_on_diagonal_and_rotated_operators(self):
        rng = np.random.default_rng(22)
        q = np.linalg.qr(rng.normal(size=(8,8)))[0]
        vals = rng.normal(size=(3,8))
        low = (q*vals[:,None])@q.T
        result,high = robust(low,vals)
        adjusted = vals.mean(0)-.35*vals.std(0)
        expected = (q*adjusted)@q.T
        np.testing.assert_allclose(result,.5*(expected+np.diag(expected.diagonal())),atol=1e-11)
        np.testing.assert_allclose(high,adjusted,atol=1e-11)


if __name__=="__main__":
    unittest.main()
