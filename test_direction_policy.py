"""Float64 chronological and fixed-geometry checks for direction-v1."""
import json
import unittest

import numpy as np

from direction_policy import fit, gather, replay, strengths
from k_policy import layout, moments


def channel(cuts=(0, 96), action=1):
    return dict(groups=[dict(cols=list(range(l, r)), action=action)
                        for l, r in zip(cuts, cuts[1:])])


def sample(n=8, channels=1):
    return np.zeros((n, channels, 8, 96)), np.ones((n, channels, 96))


class TestDirection(unittest.TestCase):
    def test_validation_scales_are_forward_and_require_both_periods(self):
        periods = [sample() for _ in range(4)]
        for p, _ in periods:
            p[:, :, 1] = 2.
        periods[2][1].fill(-1.)
        plans = fit([channel()], periods)
        g = plans["guard"][0]["groups"][0]
        self.assertAlmostEqual(g["forward_scale"][0], .5)
        self.assertLess(g["forward_scale"][1], .5)
        periods[3][1].fill(100.)
        changed = fit([channel()], periods)["guard"][0]["groups"][0]
        self.assertEqual(g["forward_scale"], changed["forward_scale"])
        missing = fit([channel()], periods[:3]+[sample(0)])
        g = missing["rematch"][0]["groups"][0]
        self.assertEqual(g["valid"], [True, False])
        self.assertEqual(g["action"], 1)

    def test_symmetric_rematch_and_latest_loss_veto(self):
        for incumbent, challenger in [(1, 5), (5, 1)]:
            periods = [sample() for _ in range(4)]
            for p, _ in periods:
                p[:, :, incumbent] = .1
                p[:, :, challenger] = 1.
            old = [channel(action=incumbent)]
            plans = fit(old, periods)
            self.assertEqual(plans["guard"][0]["groups"][0]["action"], incumbent)
            self.assertEqual(plans["rematch"][0]["groups"][0]["action"], challenger)
            periods[-1][0][:, :, challenger] = -.1
            self.assertEqual(fit(old, periods)["rematch"][0]["groups"][0]["action"], incumbent)

    def test_middle_substitution_does_not_repartition_or_replace_high(self):
        old = [channel((0, 6, 40, 96)), channel((0, 96))]
        p, y = sample(channels=2)
        p[:, :, 1] = 1.
        p[:, :, 1, 8:32] = -.1
        p[:, :, 7] = 999.  # adversarial nonzero outside the allowed middle
        p[:, :, 7, 8:32] = 1.
        plans = json.loads(json.dumps(fit(old, [(p, y)]*4), allow_nan=False))
        for plan in plans.values():
            np.testing.assert_array_equal(layout(plan)[1], layout(old)[1])
        full = plans["full"]
        self.assertEqual([g["action"] for g in full[0]["groups"]], [1, 7, 1])
        self.assertEqual(full[1]["groups"][0]["fallback"], 1)
        np.testing.assert_array_equal(gather(p, full), y)
        np.testing.assert_array_equal(gather(p, plans["rematch"]), p[:, :, 1])

    def test_exit_recovery_and_independent_groups(self):
        p, y = sample()
        p[:, :, 1] = 1.
        plan = fit([channel((0, 1, 96))], [(p, y)]*4)["guard"]
        ticks = np.arange(700)
        p, y = sample(len(ticks))
        p[:, :, 1] = 1.
        y[:80, :, 0] = -5.
        y[80:, :, 0] = 3.
        _, w = replay(plan, ticks, p, y)
        self.assertEqual(w[0, 0], 1.)
        self.assertEqual(w[180, 0], 0.)
        self.assertEqual(w[-1, 0], 1.)
        np.testing.assert_allclose(w[:, 1], 1., atol=1e-13)

    def test_delayed_replay_matches_direct_stream_with_gaps(self):
        rng = np.random.default_rng(88421)
        old = [channel((0, 1, 19, 96)), channel((0, 80, 96))]
        cal = [sample(9, 2) for _ in range(4)]
        for p, _ in cal:
            p[:, :, 1] = 2.
        plan = fit(old, cal)["guard"]
        t = np.array([0, 5, 9, 95, 96, 100, 101, 132, 400])
        p = rng.normal(size=(len(t), 2, 8, 96))
        y = rng.normal(size=(len(t), 2, 96))
        q, w = replay(plan, t, p, y)
        _, owner = layout(plan)
        raw = gather(p, plan)
        c, v = moments(raw, y, owner)
        for i, now in enumerate(t):
            delay = now - t - 96
            weight = np.where(delay >= 0, np.exp2(-delay/288.)/96., 0.)
            expected = strengths(plan, weight @ c, weight @ v)
            np.testing.assert_allclose(w[i], expected, atol=1e-13, rtol=0.)
            np.testing.assert_allclose(q[i], raw[i]*expected[owner], atol=1e-13, rtol=0.)
        y[1:] += 10000.
        changed = replay(plan, t, p, y)[0]
        np.testing.assert_array_equal(changed[t < 101], q[t < 101])
        self.assertFalse(np.allclose(changed[t == 101], q[t == 101]))

    def test_empty_calibration_and_off(self):
        old = [channel(action=0)]
        plans = fit(old, [sample(0)]*4)
        p, y = sample(2)
        p[:, :, 1:] = 3.
        q, w = replay(plans["full"], np.array([0, 96]), p, y)
        self.assertFalse(q.any() or w.any())


if __name__ == "__main__":
    unittest.main()
