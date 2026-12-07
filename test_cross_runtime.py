"""Task-specific forecast clocks, channel order, delayed settlement and portable state."""
import gzip
import json
from pathlib import Path
import tempfile
import unittest

import torch

import cross_heads
import cross_runtime
import online_policy
from gain_runtime import digest
from test_cal_runtime import plan


class CrossStream(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)
        cls.temp = tempfile.TemporaryDirectory()
        cls.folder = Path(cls.temp.name)/"fold"/"2027"
        cls.folder.mkdir(parents=True)
        rng = torch.Generator().manual_seed(8719)
        cls.x = torch.randn(5, 96, 7, generator=rng)
        cls.b = torch.randn(5, 96, 7, generator=rng)
        cls.y = cls.b + .2*cls.x
        weights, _ = cross_heads.fit(cls.x, cls.b, cls.y, 2027)
        torch.save({k:weights.pop(k) for k in ("mlp", "tcn")}, cls.folder/"heads.pt")
        torch.save(weights, cls.folder.parent/"ridge.pt")
        cls.ids = [f"id{i}" for i in range(7)]
        cls.manifest = dict(version=cross_runtime.VERSION, task="example", fold="period",
                            seed=2027, history=96, channels=cls.ids, base="fixed",
                            actions=list(cross_heads.NAMES), online_config=online_policy.CONFIG,
                            start=700, end=1200, heads_sha=digest(cls.folder/"heads.pt"),
                            ridge_sha=digest(cls.folder.parent/"ridge.pt"),
                            plans={"cal_ridge": [plan() for _ in cls.ids]})

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()
        torch.set_num_threads(cls.threads)

    def save(self, **changes):
        path = self.folder/"plans.json.gz"
        path.write_bytes(gzip.compress(json.dumps({**self.manifest, **changes}).encode(), mtime=0))

    def setUp(self):
        self.save()
        self.p = cross_runtime.load_predictor(self.folder)

    def issue(self, tick):
        return self.p.predict(tick, self.x[0], self.b[0], self.ids, self.ids, True)

    def test_clock_and_settlement(self):
        with self.assertRaises(ValueError):
            self.issue(699)
        cold = self.issue(700)
        with self.assertRaises(ValueError):
            self.p.settle(700, self.y[0], self.ids, 795)
        self.assertEqual(self.issue(795)["mass"], 0.)
        self.p.settle(700, self.y[0], self.ids, 796)
        live = self.issue(796)
        self.assertEqual(live["mass"], 1/96)
        self.assertFalse(torch.equal(live["alpha"][:, :8], cold["alpha"][:, :8]))
        torch.testing.assert_close(live["alpha"][:, 8:], cold["alpha"][:, 8:], rtol=0, atol=0)
        torch.testing.assert_close(live["prediction"], live["base_prediction"] +
                                   live["component_predictions"].sum(1), rtol=0, atol=1e-12)
        self.p.skip(795, 891)
        with self.assertRaises(ValueError):
            self.issue(1200)

    def test_reload_and_reorder(self):
        self.issue(700)
        state = self.folder/"state.pt"
        self.p.save_state(state)
        q = cross_runtime.load_predictor(self.folder).load_state(state)
        self.p.settle(700, self.y[0], self.ids, 820)
        ids = self.ids[::-1]
        q.settle(700, self.y[:1].flip(-1), ids, 820)
        expected = self.issue(820)["prediction"]
        actual = q.predict(820, self.x[:1], self.b[:1].flip(-1), self.ids, ids)
        torch.testing.assert_close(actual.flip(-1), expected, rtol=0, atol=0)
        self.save(task="other")
        with self.assertRaises(ValueError):
            cross_runtime.load_predictor(self.folder).load_state(state)

    def test_reject_mismatched_schema(self):
        for changes in (dict(history=336), dict(channels=self.ids[:-1]), dict(start=1200),
                        dict(online_config={}), dict(heads_sha="wrong")):
            self.save(**changes)
            with self.assertRaises(ValueError):
                cross_runtime.load_predictor(self.folder)
        with self.assertRaises(ValueError):
            self.p.predict(700, self.x[0], self.b[0], ["id0"]*7, self.ids)


if __name__ == "__main__":
    unittest.main()
