import copy
import unittest

import torch

from adaptive_experts import ExpertBank
from oci_net import Geometry


class OrthogonalExpertTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(9833)
        torch.set_num_threads(1)
        self.z = torch.randn(3, 73, 2, 8, dtype=torch.float64)
        u = torch.linalg.qr(torch.randn(3, 73, 4, dtype=self.z.dtype)).Q
        owners = torch.tensor([[0, 1, 0, -1], [1, 1, -1, -1], [-1, -1, -1, -1]])
        # Padded input columns are arbitrary and can include nonfinite values.
        u.masked_fill_(owners[:, None] == -1, float("nan"))
        self.g = Geometry(u, owners, 2, torch.tensor([0, 2, 1])).validate()

    def learned(self, kind):
        net = ExpertBank(kind, 2, width=8, states=3, budget=1024).double()
        out = net(self.z, self.g)
        self.assertTrue(torch.equal(out, torch.zeros_like(out)))
        # Nonzero parameter updates make symmetry tests sensitive to actual projections.
        opt = torch.optim.AdamW(net.parameters(), lr=.03)
        for _ in range(2):
            opt.zero_grad()
            loss = (net(self.z, self.g) - torch.ones_like(out)).square().sum()
            loss.backward()
            opt.step()
        self.assertGreater(float(net(self.z, self.g).detach().norm()), .001)
        return net.eval()

    def test_padding_orthogonality_and_projection_bound(self):
        for kind in ("shared", "private", "linear_pair", "tcn_pair"):
            net = self.learned(kind)
            coeff = net(self.z, self.g)
            self.assertTrue(torch.isfinite(coeff).all())
            self.assertEqual(float(coeff[self.g.owner < 0].detach().norm()), 0.)
            u = self.g.columns()
            q = u[:, None] * self.g.masks()[:, :, None]
            parts = q @ coeff[:, None]
            torch.testing.assert_close(parts, q @ (q.mT @ parts), atol=1e-10, rtol=1e-10)
            torch.testing.assert_close(parts.sum(1), u @ coeff, atol=1e-10, rtol=1e-10)
            self.assertTrue((parts[:, 0] * parts[:, 1]).sum(1).abs().max() < 1e-10)
            self.assertTrue((parts.square().sum(2) <= 73 + 1e-10).all())
            short = self.z[:, :9]
            empty = Geometry(u[:, :9, :0], self.g.owner[:, :0], 2, self.g.state)
            self.assertEqual(net(short, empty).shape, (3, 0, 2))

    def test_within_group_rotations_and_owner_relabeling(self):
        rotated = self.g.basis.clone()
        for i in range(len(rotated)):
            for mask in self.g.masks()[i]:
                r = int(mask.sum())
                if r:
                    rot = torch.linalg.qr(torch.randn(r, r, dtype=rotated.dtype)).Q
                    rotated[i, :, mask] = rotated[i, :, mask] @ rot
        new = Geometry(rotated, self.g.owner, 2, self.g.state)
        owners = torch.where(self.g.owner >= 0, 1 - self.g.owner, -1)
        relabeled = Geometry(rotated, owners, 2, self.g.state)
        for kind in ("shared", "private", "linear_pair", "tcn_pair"):
            net = self.learned(kind)
            expected = self.g.columns() @ net(self.z, self.g)
            torch.testing.assert_close(new.columns() @ net(self.z, new), expected, atol=1e-10, rtol=1e-10)
            reordered = copy.deepcopy(net)
            if len(reordered.heads) == 2:
                reordered.heads = reordered.heads[::-1]
            actual = relabeled.columns() @ reordered(self.z, relabeled)
            torch.testing.assert_close(actual, expected, atol=1e-10, rtol=1e-10)

    def test_group_conditioning_changes_shared_prediction(self):
        net = self.learned("shared")
        one = ExpertBank("union", 1, width=8, states=3, budget=1024).double()
        one.load_state_dict(net.state_dict())
        merged = Geometry(self.g.basis, self.g.owner.clamp(max=0), 1, self.g.state)
        two_predictions = net(self.z, self.g)
        one_prediction = one(self.z, merged)
        self.assertGreater(float((one_prediction[0] - two_predictions[0]).detach().norm()), 1e-7)
        # A sole active group uses an identical projector under either owner label.
        torch.testing.assert_close(one_prediction[1], two_predictions[1], atol=1e-10, rtol=1e-10)

    def test_private_gradients_and_matching(self):
        net = self.learned("private")
        net.zero_grad(set_to_none=True)
        net(self.z, self.g)[self.g.owner == 0].sum().backward()
        self.assertGreater(sum(p.grad.norm().item() for p in net.heads[0].parameters()), 0)
        self.assertEqual(sum(p.grad.norm().item() for p in net.heads[1].parameters()), 0)
        alt = self.learned("tcn_pair")
        mixed = copy.deepcopy(net)
        mixed.heads[1] = copy.deepcopy(alt.heads[1])
        expected = torch.where((self.g.owner == 1)[..., None], alt(self.z, self.g), net(self.z, self.g))
        torch.testing.assert_close(mixed(self.z, self.g), expected, atol=1e-10, rtol=1e-10)

    def test_near_budget_and_version_shape(self):
        for kind, slots in (("union", 1), ("shared", 2), ("private", 2), ("atomic", 3), ("tcn_pair", 2)):
            net = ExpertBank(kind, slots)
            self.assertLess(abs(sum(p.numel() for p in net.parameters()) - 16000), 400)
        with self.assertRaises(ValueError):
            ExpertBank("union", 2)


if __name__ == "__main__":
    unittest.main()
