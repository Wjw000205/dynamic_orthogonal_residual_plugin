import copy
import json
import unittest
import numpy as np
import torch
from pathlib import Path
from confirmation import Policy,select_frames,USAGE
from settings import fingerprint
from regress_v03 import checks
from plugin import Plugin
from gain_actions import FrozenActionRouter


class EvidenceTests(unittest.TestCase):
    def test_actual_projected_risk_and_calibration_lifecycle(self):
        evidence=checks()
        for result in evidence["confirmation"].values():
            self.assertAlmostEqual(result["old_conditional_increment"],.5)
            self.assertAlmostEqual(result["repaired"]["selected_gain"],.1)
            self.assertGreater(result["positive"]["relative_to_root"],0.)

    def test_stale_dependencies_and_legacy_access(self):
        path=Path("reports_v02/runs/DLinear/2027/legacy/legacy/plugin.pt")
        old=Plugin.load(path,legacy_replay=True)
        self.assertTrue(old.gate())
        p=Plugin.load(path)
        self.assertFalse(p.gate())
        split=p.meta["splits"]["select"]
        origins=np.arange(split["start"],split["start"]+split["used"])
        p.select(np.ones(len(origins)),np.zeros(len(origins)),origins)
        for edit in ("candidate","router","mask","schema","selection"):
            q=copy.deepcopy(p)
            with torch.no_grad():
                if edit=="candidate":next(q.experts.parameters()).add_(.1)
                elif edit=="router":q.cutoff.add_(.1)
                elif edit=="mask":q.mask.logical_not_()
                elif edit=="schema":q.meta["scale"]="other"
                else:q.selection["n"]+=1
            with self.assertRaises(ValueError):q.gate()

    def test_weighting_differs_with_unequal_blocks(self):
        from dataclasses import asdict
        h=1
        origins=np.array([0,10,11,12,13,14])
        # Within each nonempty block, state 1 has an opposite incremental gain.
        gp=np.ones(6)
        gc=gp+np.array([3,-1,-1,-1,-1,-1])
        decisions=[]
        for weighting in ("origin","equal_block"):
            record=dict(policy=asdict(Policy(10,min_blocks=2,risk_weighting=weighting)),h=h,
                        ranges={"G_confirm":(0,20),"final_test":(21,40)},upstream_data_usage={k:[] for k in USAGE})
            record["id"]=fingerprint(record)
            ans=select_frames(record,origins,np.ones(6,int),gp,gc)
            decisions.append(ans["choices"]["1"]["use"])
        self.assertEqual(decisions,["parent","child"])

    def test_gain_router_has_no_label_input(self):
        root=Path("reports_v03/synthetic/2027")
        if not (root/"gain_actions.json").exists():self.skipTest("run synthetic fit first")
        router=FrozenActionRouter.load(root,"linear_gain").eval()
        x=torch.randn(4,96,4);b=torch.ones(4,16,1)
        with torch.no_grad():
            result=router(x,b)
            torch.testing.assert_close(result["prediction"],b+result["components"].sum(1))
            torch.testing.assert_close(router(x,b,False),result["prediction"])
            self.assertTrue(result["eligible"].gather(1,result["raw_action"][:,None]).all())

if __name__=="__main__":
    unittest.main(verbosity=2)
