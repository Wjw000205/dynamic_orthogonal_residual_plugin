import json
import unittest

import torch

from adaptive_policy import (FIXED, apply_policy, choose_policies, group_geometry,
                             policy_geometry, required_experts)
from oci_net import Geometry


class PolicyTests(unittest.TestCase):
    def setUp(self):
        self.start = 5000
        self.origins = torch.tensor([0, 200, 252, 504, 756]) + self.start
        self.g = self.geometry([0]*5)
        self.scores = {k: torch.zeros(5, 4) for k in FIXED}
        self.gate = {k: torch.ones(5, 4) for k in FIXED}

    def geometry(self, states):
        n = len(states)
        basis = torch.eye(96)[:, :4].expand(n, -1, -1)
        owner = torch.tensor([[0, 1, 1, -1]]).expand(n, -1)
        return Geometry(basis, owner, 2, torch.tensor(states))

    def plans(self):
        p = choose_policies(self.g, self.scores, self.g, self.gate, self.origins, self.start)
        return json.loads(json.dumps(p, allow_nan=False))

    def test_select_grouping_and_match(self):
        self.scores["private"][:,0] = 4.
        self.scores["linear_pair"][:,1:3] = 3.
        self.scores["union_tcn"][:,:3] = 2.5
        self.scores["atomic"][:,3] = 1000.  # padded column
        p = self.plans()
        self.assertEqual(len(p),28)
        self.assertEqual(required_experts(p["adaptive_same"],self.g), {"union_tcn"})
        self.assertEqual(required_experts(p["adaptive_match"],self.g), {"private","linear_pair"})
        self.assertEqual(required_experts(p["owner_same"],self.g), {"linear_pair"})
        self.assertEqual(required_experts(p["owner_match"],self.g), {"private","linear_pair"})
        self.assertEqual(required_experts(p["shared"],self.g), {"shared"})
        g = policy_geometry(p["adaptive_match"],self.g)
        torch.testing.assert_close(g.owner,self.g.owner)
        self.assertTrue(torch.equal(g.columns(),self.g.columns()))
        pred = apply_policy(p["adaptive_match"],self.g,
                            {"private":torch.ones(5,4,2),"linear_pair":torch.full((5,4,2),2.)})
        torch.testing.assert_close(pred,torch.tensor([1.,2.,2.,0.])[None,:,None].expand_as(pred))

    def test_atomic_and_ties(self):
        p = self.plans()
        self.assertEqual(required_experts(p["adaptive_match"],self.g), {"union"})
        self.scores["atomic_tcn"][:,1] = 3.
        self.scores["atomic_linear"][:,2] = 5.
        p = self.plans()
        g = policy_geometry(p["adaptive_match"],self.g)
        self.assertTrue(torch.equal(g.owner[0],torch.tensor([0,1,2,-1])))
        self.assertEqual(required_experts(p["adaptive_match"],g),{"atomic","atomic_tcn","atomic_linear"})
        self.assertTrue(torch.equal(group_geometry(self.g,"union_tcn").owner[0],torch.tensor([0,0,0,-1])))

    def test_gates_are_chronological_and_independent(self):
        # First component wins three periods, including the last.
        # Second wins three periods but loses the last. Crossing row is irrelevant.
        self.gate["private"][0,0] = -.1
        self.gate["private"][-1,1:3] = -.1
        self.gate["private"][1,:] = -1000.
        p = self.plans()
        plan = p["private_gate"]
        choices = plan["states"]["0"]["groups"]
        self.assertEqual(choices["0"]["gate"]["n"],4)
        self.assertTrue(choices["0"]["enabled"])
        self.assertFalse(choices["1"]["enabled"])
        raw = {"private":torch.ones(5,4,1)}
        self.assertEqual(float(apply_policy(plan,self.g,raw).sum()),5.)
        self.assertEqual(float(apply_policy(p["private"],self.g,raw).sum()),15.)
        self.gate["private"][0,0] = -100.
        self.assertFalse(self.plans()["private_gate"]["states"]["0"]["groups"]["0"]["enabled"])

    def test_unseen_state_falls_back_or_disables(self):
        p = self.plans()
        new = self.geometry([2])
        coeff = {"union":torch.ones(1,4,3)}
        self.assertEqual(required_experts(p["adaptive_match"],new),{"union"})
        self.assertEqual(required_experts(p["adaptive_match_gate"],new),set())
        self.assertEqual(float(apply_policy(p["adaptive_match_gate"],new,coeff).sum()),0.)
        self.assertEqual(float(apply_policy(p["adaptive_match"],new,coeff).sum()),9.)
        self.assertTrue(torch.equal(policy_geometry(p["adaptive_match"],new).owner[0],torch.tensor([0,0,0,-1])))


if __name__=="__main__":
    unittest.main()
