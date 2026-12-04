import tempfile
import unittest

import numpy as np
import pandas as pd

from weather_split_stats import summarize


def fixture():
    rows=[]
    for fold,start in (("f1",0),("f2",50)):
        for origin in range(start,start+12):
            for seed,sgn in ((2027,1),(2028,-1)):
                for arm,mult in (("joint",2),("mlp_matched",1),("radial",0),("tangent",-1)):
                    gain = (origin-start+1)*mult*.0001 + sgn*.09
                    if arm=="mlp_matched":
                        gain=0.
                    mse=1.-gain
                    rows.append(dict(fold=fold,seed=seed,arm=arm,origin=origin,
                                     timestamp=pd.Timestamp("2021-01-01")+pd.Timedelta(minutes=10*origin),
                                     base_mse=1.5,base_mae=1.2,anchor_mse=1.,anchor_mae=.93,
                                     mse=mse,mae=.9,energy=.02,inner=(.02+gain)/2,
                                     radial_gain=gain/2,tangent_gain=gain/2))
    return pd.DataFrame(rows)


class SplitStatsTest(unittest.TestCase):
    def test_equal_fixed_seed_contrast_and_persistence(self):
        df=fixture()
        with tempfile.TemporaryDirectory() as path:
            tables=summarize(df,path,horizon=3,n_boot=200)
        p=tables["paired"].query("fold=='all' and arm=='joint' and reference=='mlp_matched' and metric=='mse'").iloc[0]
        self.assertEqual(p.n_origins,24)
        self.assertAlmostEqual(p.reference_minus_arm,.0013)
        self.assertLess(p.upper-p.lower,.002)
        per=tables["by_seed"].query("arm=='joint'").sort_values("seed")
        self.assertEqual(per.anchor_positive_folds.tolist(),[2,0])
        self.assertEqual(tables["summary"].query("arm=='joint'").iloc[0].anchor_positive_folds,2)

    def test_no_blocks_cross_dates_or_gaps(self):
        df=fixture()
        # A clock discontinuity within one fold and missing origin within the other.
        df.loc[(df.fold=="f1")&(df.origin>=7),"timestamp"]+=pd.Timedelta(minutes=20)
        df=df[df.origin!=55]
        with tempfile.TemporaryDirectory() as path:
            t=summarize(df,path,horizon=3,n_boot=50)
        self.assertEqual(t["segments"].n_origins.tolist(),[7,5,5,6])
        self.assertEqual(t["segments"].bootstrap_eligible.tolist(),[True,False,False,True])
        p=t["paired"].query("fold=='all'").iloc[0]
        self.assertEqual(p.covered_origins,13)
        self.assertEqual(p.n_origins,23)
        self.assertTrue(np.isnan(p.lower))
        self.assertTrue(np.isfinite(p.covered_lower))

    def test_reject_unpaired_or_inconsistent_values(self):
        df=fixture()
        with tempfile.TemporaryDirectory() as path:
            with self.assertRaises(ValueError):
                summarize(df.iloc[1:],path,horizon=3,n_boot=20)
            df.loc[0,"radial_gain"]+=.1
            with self.assertRaises(AssertionError):
                summarize(df,path,horizon=3,n_boot=20)


if __name__=="__main__":
    unittest.main()
