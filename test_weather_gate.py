import json
import unittest

import numpy as np

from weather_gate import calibration_policy


class ChronologicalCalibrationTest(unittest.TestCase):
    def test_crossing_windows_are_excluded_from_period_decisions(self):
        origins = np.arange(100, 138)
        base = np.ones(38)
        corrected = np.zeros(38)
        corrected[[8, 9, 18, 19, 28, 29]] = 100
        result = calibration_policy(origins, base, corrected, 3)
        self.assertTrue(result["enabled"])
        self.assertFalse(result["mean_gate_enabled"])
        self.assertEqual(result["n_cross_boundary"], 6)
        self.assertEqual(result["n_used"], 32)
        self.assertEqual(result["n_nonoverlap"], 12)
        self.assertEqual([p["n_origins"] for p in result["periods"]], [8]*4)
        self.assertEqual(result["periods"][-1]["stop"], 140)
        self.assertEqual(result["pooled_gain"], 1)
        self.assertEqual(json.loads(json.dumps(result, allow_nan=False)), result)

    def test_last_period_and_pooled_gain_each_must_pass(self):
        origins = [0, 1, 2, 3]
        base = np.ones(4)
        r = calibration_policy(origins, base, [0,0,0,2], 1)
        self.assertTrue(r["mean_gate_enabled"])
        self.assertFalse(r["enabled"])
        r = calibration_policy(origins, base, [0,5,0,0], 1)
        self.assertEqual(r["positive_periods"], 3)
        self.assertFalse(r["enabled"])
        self.assertTrue(calibration_policy(origins, base, [0,2,0,0], 1)["enabled"])
        self.assertFalse(calibration_policy(origins, base, [0,0,0,1], 1)["enabled"])
        self.assertFalse(calibration_policy(origins, base, [1,1,0,0], 1)["enabled"])

    def test_sparse_origins_are_split_by_time_and_missing_period_disables(self):
        origins = [0, 1, 2, 3, 21, 29, 35, 37]
        result = calibration_policy(origins, np.ones(8), np.zeros(8), 3)
        self.assertEqual([p["n_origins"] for p in result["periods"]], [4,0,1,2])
        self.assertEqual(result["n_nonoverlap"], 4)
        self.assertFalse(result["enabled"])
        self.assertIsNone(result["periods"][1]["gain"])

    def test_invalid_pairs(self):
        for origins, base, corrected, h in [
            ([1,0], [0,0], [0,0], 1),
            ([0,0], [0,0], [0,0], 1),
            ([0], [1], [np.nan], 1),
            ([0], [1], [0], 0),
            ([0,1], [1], [0,0], 1),
        ]:
            with self.assertRaises(ValueError):
                calibration_policy(origins, base, corrected, h)
