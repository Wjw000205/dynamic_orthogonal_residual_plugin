"""Deterministic float64 checks for the period diagnostics and fitted attenuation."""
import unittest

import numpy as np
import pandas as pd

from cal_policy import (
    FEATURES, PRIOR, VARIANTS, apply, describe, fit_model, period_weights, signals, simple_qp,
)


class PeriodTests(unittest.TestCase):
    def test_weighted_delete_one_and_partial_reversal(self):
        # Unit power, period optima .6 and .15. Deleting either period leaves
        # the other optimum, so the absolute jackknife spread is .225.
        a, x = signals([.2, -.7, 1e6], [1., 1., 1.], [3, 1, 0])
        self.assertAlmostEqual(a, .4875)
        np.testing.assert_allclose(x, [1., .225/a, .25, 1.-.3/a], atol=1e-12)
        # Reorder active periods. Only the recent reversal should change.
        b, y = signals([-.7, .2], [1., 1.], [1, 3])
        self.assertAlmostEqual(a, b)
        np.testing.assert_allclose(y, [*x[:3], 0.], atol=1e-12)

    def test_instability_uses_executed_strength(self):
        # Every full-strength prediction loses, but scaling the correction
        # to .25 gives a positive gain on every block.
        a, x = signals([-.5]*4, [1.]*4, [1]*4)
        self.assertAlmostEqual(a, .25)
        np.testing.assert_allclose(x, [1., 0., 0., 0.], atol=1e-12)

    def test_missing_or_sparse_support(self):
        a, x = signals([1.], [1.], [0])
        self.assertEqual(a, 0.)
        np.testing.assert_array_equal(x, np.ones(4))
        a, x = signals([0.], [1.], [100])
        self.assertEqual(a, .5)
        self.assertEqual(x[1], 1.)
        # With historical support only, reversal backs off to instability.
        a, x = signals([0.]*4 + [.2, -1.], [1.]*6, [0]*4 + [3, 1])
        self.assertAlmostEqual(a, .45)
        np.testing.assert_allclose(x[2:], [.25, .25], atol=1e-12)
        for invalid in ([-1.], [np.nan], [np.inf], [1., 2.]):
            with self.subTest(weight=invalid), self.assertRaises(ValueError):
                signals([0.], [1.], invalid)

    def test_transfer_cap_and_excluded_selection(self):
        month = {"support": np.array([1., 2., 3., 4., 1e5])}
        w = period_weights(month, [month]*3)
        np.testing.assert_array_equal(w[:4], [1., 2., 3., 4.])
        past = w[4:].reshape(3, 4)
        self.assertAlmostEqual(past.sum(), 5.)
        np.testing.assert_allclose(past[1:], .7*past[:-1])
        with self.assertRaises(ValueError):
            period_weights(month, [month]*4)

    def test_history_rotated_into_current_frame(self):
        q = np.array([[1., 1.], [1., -1.]])/np.sqrt(2.)
        old = dict(support=np.ones(5), low=np.zeros((5, 1, 3, 2, 2)),
                   high=np.zeros((5, 1, 3, 2)))
        old["power_low"] = np.zeros_like(old["low"])
        old["power_high"] = np.zeros_like(old["high"])
        old["low"][:, 0, 1] = [[0., .5], [.5, 0.]]
        old["power_low"][:, 0, 1] = np.eye(2)
        old["high"][:, 0, 2] = [-1., 0.]
        old["power_high"][:, 0, 2] = 1.
        old["low"][4] = old["high"][4] = 1e6
        current = {k: np.zeros_like(v) for k, v in old.items()}
        plan = dict(q=q, groups=[
            dict(cols=[0], band="low", action=1, alpha=.75),
            dict(cols=[1], band="low", action=1, alpha=.25),
            dict(cols=[2, 3], band="tail", action=2, alpha=.25),
        ])
        rows = describe(plan, 0, current, [old])
        self.assertEqual([r["band_class"] for r in rows], ["low", "low", "high"])
        for row in rows:
            np.testing.assert_allclose([row[k] for k in FEATURES], [1., 0., 0., 0.], atol=1e-12)
        plan["groups"][0]["alpha"] = .5
        with self.assertRaises(ArithmeticError):
            describe(plan, 0, current, [old])


def risks():
    # The low band overshoots for expert 1, while expert 2 needs full strength.
    return pd.DataFrame([
        dict(band_class=band, action=j, weighted_energy=1., weighted_cross=cross,
             intercept=1., uncertainty=0., instability=0., reversal=0.)
        for band, j, cross in (("low", 1, .1), ("low", 2, 1.), ("high", 1, 1.2))
    ])


class AttenuationTests(unittest.TestCase):
    def test_correlated_qp_faces(self):
        # Construct exact optima via the KKT conditions of a strictly convex problem.
        rng = np.random.default_rng(742)
        x = rng.normal(size=(12, 4))
        h = x.T@x + .1*np.eye(4)
        for answer, multiplier in [
            ([0., 0., 0., 0.], 0.), ([.1]*4, 0.), ([0., .1, .2, 0.], 0.),
            ([.4, 0., .6, 0.], .8), ([1., 0., 0., 0.], 1.3), ([.25]*4, .4),
        ]:
            expected = np.asarray(answer)
            b = h@expected + multiplier - .7*(expected == 0.)
            with self.subTest(answer=answer):
                np.testing.assert_allclose(simple_qp(h, b), expected, rtol=0., atol=1e-12)

    def test_band_expert_shrink_and_backoff(self):
        rows = risks()
        model = fit_model(rows, "constant_by_expert")
        low = model["low"]
        parent = .9/(2.+.01)
        self.assertAlmostEqual(low["parent"][0], parent)
        self.assertAlmostEqual(low["1"][0], (.9+.1*parent)/1.1)
        self.assertAlmostEqual(low["2"][0], .1*parent/1.1)
        np.testing.assert_array_equal(low["6"], low["parent"])
        self.assertEqual(model["high"]["1"][0], 0.)
        # In the full fit the three unused covariates retain prior mass.
        # The sum constraint binds for expert 1 and shifts the intercept too.
        beta = fit_model(rows, "cal")["low"]["1"]
        free = np.array([low["1"][0], *PRIOR[1:]])
        normal = 1./np.array([1.1, .1, .1, .1])
        expected = free - normal*(free.sum()-1.)/normal.sum()
        np.testing.assert_allclose(beta, expected, rtol=0., atol=1e-12)
        sparse = fit_model(rows[rows.band_class == "low"], "cal")
        np.testing.assert_array_equal(sparse["high"]["1"], PRIOR)
        pooled = fit_model(rows, "constant")
        self.assertAlmostEqual(pooled["all"]["parent"][0], .7/(3.+.015))

    def test_monotone_attenuation_and_ablations(self):
        plan = dict(q=np.eye(2), groups=[dict(action=1, alpha=.8), dict(action=2, alpha=0.)])
        for name, (_, _, indices) in VARIANTS.items():
            model = fit_model(risks(), name)
            for weights in model.values():
                for beta in weights.values():
                    self.assertGreaterEqual(min(beta), 0.)
                    self.assertLessEqual(sum(beta), 1.+1e-12)
                    for j in set(range(4))-set(indices):
                        self.assertEqual(beta[j], 0.)
            for feature in FEATURES[1:]:
                last = .8
                for value in (0., .25, .5, 1.):
                    row = dict(intercept=1., uncertainty=0., instability=0., reversal=0.)
                    row[feature] = value
                    rows = [dict(row, band_class=band) for band in ("low", "high")]
                    active, closed = apply(plan, rows, model)["groups"]
                    self.assertGreaterEqual(active["alpha"], 0.)
                    self.assertLessEqual(active["alpha"], last)
                    self.assertEqual(active["alpha_before"], .8)
                    self.assertFalse(closed["enabled"])
                    self.assertEqual(closed["alpha"], 0.)
                    last = active["alpha"]
                    untouched = apply(plan, rows, model, only="high")["groups"][0]
                    self.assertEqual(untouched["alpha"], .8)
        with self.assertRaises(ValueError):
            apply(plan, [], model)


if __name__ == "__main__":
    unittest.main()
