import tempfile
import unittest
from pathlib import Path

import torch

import cross_heads
import direction_heads as heads


class DirectionHeads(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        torch.manual_seed(810)
        cls.x = torch.randn(16, 120, 3)
        cls.b = torch.randn(16, 96, 3)
        cls.y = .6 * cls.b + .25 * cls.x[:, -96:]
        cls.ids = ["a", "b", "c"]
        cls.bundle, cls.stats = heads.fit(cls.x, cls.b, cls.y, 2027, cls.ids)

    def test_roundtrip_and_mask(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"experts.pt"
            torch.save(self.bundle, path)
            model = heads.load(path, "cpu", self.ids)
            with self.assertRaises(ValueError):
                heads.load(path, channel_ids=self.ids[::-1])
            q = model(self.x, self.b)
            self.assertEqual(q.shape, (16, 3, 8, 96))
            self.assertEqual(q.dtype, torch.float64)
            old = cross_heads.load(self.bundle["original"])(self.x, self.b)
            torch.testing.assert_close(q[:, :, :7], old, rtol=0., atol=0.)
            self.assertTrue(torch.isfinite(q).all())
            self.assertEqual(int(q[:, :, 7, :8].count_nonzero()), 0)
            self.assertEqual(int(q[:, :, 7, 32:].count_nonzero()), 0)
            self.assertGreater(float(q[:, :, 7, 8:32].std(0).mean()), 0.)

    def test_mid_target_and_cross_channel_response(self):
        basis = heads.cosine_basis(96)[:, 8:32]
        target = (self.y.double()-self.b.double()).mT @ basis
        torch.testing.assert_close(self.bundle["mid_phase"]["mean"], target.mean(0))
        self.assertEqual(self.stats["mid_phase"]["steps"], 6)
        model = heads.Experts(self.bundle)
        x = self.x.clone()
        x[:, -96:, 0] += basis[:, 3].float()
        diff = model(x, self.b)[:, :, 7] - model(self.x, self.b)[:, :, 7]
        self.assertGreater(float(diff[:, 1:].abs().max()), 0.)

    def test_invalid_version(self):
        with self.assertRaises(ValueError):
            heads.Experts(dict(self.bundle, version="old"))


if __name__ == "__main__":
    unittest.main()
