"""Small independent checks for the exploratory chronological contrasts."""
import unittest

import numpy as np

from audit_blend_transfer import H, fit_static, shrink


class TransferTest(unittest.TestCase):
    def test_same_k_moves_known_boundary(self):
        p = np.zeros((4, 1, 3, H))
        p[:, :, 1] = 2.
        p[:, :, 2] = -1.
        y = np.ones((4, 1, H))
        y[:, :, 13:] = -1.
        old = [dict(groups=[dict(cols=list(range(30)), action=1),
                            dict(cols=list(range(30, H)), action=2)])]
        rules, gains, moved = fit_static(p, y, old)
        self.assertEqual(moved, 1)
        self.assertEqual(rules["match"][0]["groups"][0]["cols"], list(range(30)))
        a, b = rules["recut"][0]["groups"]
        self.assertEqual(a["cols"], list(range(13)))
        self.assertEqual((a["action"], a["alpha"], b["action"], b["alpha"]), (1, .5, 2, 1.))
        self.assertAlmostEqual(gains["recut"], 1.)
        self.assertGreater(gains["recut"], gains["match"])
        self.assertGreater(gains["match"], gains["scale"])

    def test_independent_group_factors_with_zero_and_clipping(self):
        q = np.array([[[2., 2., 0.], [1., 1., 1.]]])
        y = np.array([[[0., 2., 7.], [-1., 3., 3.]]])
        owner = np.array([[0, 0, 1], [2, 3, 3]])
        np.testing.assert_allclose(shrink(q, y, owner), [.5, 0., 0., 1.], atol=1e-12)


if __name__ == "__main__":
    unittest.main()
