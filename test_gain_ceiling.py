import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from gain_ceiling import run, solve_low, verify_low


class GainCeilingTests(unittest.TestCase):
    def test_two_actions_analytic_optimum_and_tampered_dual(self):
        rng = np.random.default_rng(23)
        q = np.linalg.qr(rng.normal(size=(8,8)))[0]
        d = np.stack([np.zeros((8,8)),q@np.diag([1,-1,2,-2,3,-3,4,-4])@q.T])
        with threadpool_limits(1):
            frame,actions,bound = solve_low(d, {})
        values = verify_low(d,frame,actions,bound)
        self.assertAlmostEqual(values["lower"],10.)
        self.assertGreaterEqual(values["upper"],10.)
        self.assertLess(values["upper"]-10.,1e-4)
        with self.assertRaises(ArithmeticError):
            verify_low(d,frame,actions,-np.eye(8))

    def test_full_archive_replay_and_weighting(self):
        with tempfile.TemporaryDirectory() as folder, threadpool_limits(1):
            root = Path(folder)
            names = ["rain (mm)"]+[f"c{i}" for i in range(20)]
            for month,n in [(1,20),(2,60)]:
                period = root/f"2000-{month:02d}"
                period.mkdir()
                for seed in [1,2]:
                    low = np.zeros((21,7,8,8))
                    high = np.zeros((21,7,88))
                    low[:,2,1,1] = month
                    low[:,6,2,2] = seed
                    # The two high modes belong to one fixed band, and prefer different actions.
                    high[0,1,0] = 4.
                    high[0,2,1] = 6.
                    np.savez(period/f"evaluation_{seed}.npz",low=low,high=high,
                             n=n,channels=names,base=np.full(21,21.))
            run(root,False)
            run(root,True)
            summary = pd.read_csv(root/"ceiling_summary.csv").set_index(["scope","pool"])
            self.assertEqual(summary.loc[("all","full"),"n"],80)
            self.assertAlmostEqual(summary.loc[("all","ridge_low"),"lower"],1.75)
            self.assertAlmostEqual(summary.loc[("all","low"),"lower"],3.25)
            self.assertAlmostEqual(summary.loc[("no_rain","full"),"lower"],3.25)
            self.assertAlmostEqual(summary.loc[("all","full"),"fixed"],3.25+6/21)
            self.assertAlmostEqual(summary.loc[("all","full"),"diagonal"],3.25+10/21)


if __name__=="__main__":
    unittest.main()
