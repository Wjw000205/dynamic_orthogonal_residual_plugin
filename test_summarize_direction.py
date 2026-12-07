"""Synthetic checks for weighting, pairing, signed gains and stability."""
import unittest

import numpy as np
import pandas as pd

from summarize_direction import ARMS, SEEDS, check_fold, markdown, summarize


def panel(fold, ticks, gain):
    rows = []
    for index, seed in enumerate(SEEDS):
        for tick in ticks:
            for arm in ARMS:
                change = gain + (index-1)*.01 if arm in ("full","full_hf") else 0.
                rows.append(dict(fold=fold, seed=seed, origin=tick, arm=arm,
                                 mse=2.-change, mae=1.-change/2,
                                 low=change*.5, mid=change*.6, high=-change*.1))
    return pd.DataFrame(rows)


class DirectionSummaryTest(unittest.TestCase):
    def test_weighting_intervals_and_leave_one_out(self):
        # Only the long run qualifies for resampling. The short run still affects
        # the global point estimate and forces the leave-one-out criterion to fail.
        a = panel("a", range(192), .5)
        b = panel("b", range(400,448), -.25)
        check_fold(a, "a", range(192))
        check_fold(b, "b", range(400,448))
        tables = summarize(pd.concat([a, b], ignore_index=True))
        row = tables["stability"].query("arm=='full' and reference=='base' and metric=='mse'").iloc[0]
        self.assertEqual(row.n_origins, 240)
        self.assertEqual(row.covered_origins, 192)
        self.assertAlmostEqual(row.gain, .35)
        self.assertAlmostEqual(row.covered_mean, .5)
        self.assertAlmostEqual(row.covered_lower, .5)
        self.assertAlmostEqual(row.covered_upper, .5)
        self.assertAlmostEqual(row.loo_min, -.25)
        self.assertEqual(row.seed_wins, len(SEEDS))
        self.assertFalse(row.stable)
        tie = tables["stability"].query("arm=='full_hf' and reference=='full' and metric=='mse'").iloc[0]
        self.assertFalse(tie.stable)
        self.assertEqual(tie.seed_wins, 0)
        self.assertEqual(tie.ties, "a b")
        report = markdown({k: v.assign(task="fixture") for k,v in tables.items()})
        self.assertIn("80.00%", report)
        self.assertIn("full_hf", report)
        self.assertIn(str(SEEDS[-1]), report)

    def test_reject_unpaired_or_nonadditive_scores(self):
        df = panel("a", [7,8], .25)
        with self.assertRaises(ValueError):
            check_fold(df.iloc[1:], "a", [7,8])
        with self.assertRaises(ValueError):
            check_fold(df.assign(mid=np.nan), "a", [7,8])
        with self.assertRaises(AssertionError):
            check_fold(df.assign(high=0.), "a", [7,8])
        df.loc[0,"mae"] += .01
        with self.assertRaises(AssertionError):
            check_fold(df, "a", [7,8])


if __name__ == "__main__":
    unittest.main()
