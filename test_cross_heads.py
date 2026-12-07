"""CPU parity with the frozen Weather implementation and variable-schema checks."""
import unittest

import torch

import cross_heads
import gain_heads


class CrossHeads(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def sample(self, history, channels):
        rng = torch.Generator().manual_seed(3904)
        x = torch.randn(5, history, channels, generator=rng)
        b = torch.randn(5, 96, channels, generator=rng)
        return x, b, b + .1*x[:, -96:] - .2

    def test_exact_weather_parity(self):
        x, b, y = self.sample(336, 21)
        old, prior = gain_heads.fit(x, b, y, 2027)
        new, receipt = cross_heads.fit(x, b, y, 2027)
        for key in ("center", "scale", "intercept", "ridge", "mlp", "tcn"):
            torch.testing.assert_close(old[key], new[key], rtol=0, atol=0)
        for name in ("mlp", "tcn"):
            self.assertEqual(prior[name]["curve"], receipt[name]["curve"])
        self.assertEqual(prior["params"], receipt["params"])
        torch.testing.assert_close(gain_heads.load(old)(x, b), cross_heads.load(new)(x, b),
                                   rtol=0, atol=0)

    def test_variable_history_and_schema(self):
        for history, channels in [(96, 7), (512, 2), (720, 1)]:
            with self.subTest(history=history, channels=channels):
                x, b, y = self.sample(history, channels)
                weights, _ = cross_heads.fit(x, b, y, 2028)
                model = cross_heads.load(weights)
                output = model(x, b)
                self.assertEqual(output.shape, (5, channels, 7, 96))
                self.assertTrue(torch.isfinite(output).all())
                with self.assertRaises(ValueError):
                    model(x[:, :-1], b)
                with self.assertRaises(ValueError):
                    model(x, b[:, :-1])
                with self.assertRaises(ValueError):
                    cross_heads.load(dict(weights, channels=channels+1))
                with self.assertRaises(ValueError):
                    cross_heads.load(dict(weights, version=gain_heads.VERSION))

    def test_forecast_patch_alignment(self):
        x, b, _ = self.sample(512, 2)
        z = torch.cat([x,b], dim=1).transpose(1,2)
        net = cross_heads._network("tcn", z.shape[-1], "cpu")
        patches = []
        hook = net.patch.register_forward_pre_hook(lambda _, args: patches.append(args[0]))
        net(z)
        hook.remove()
        self.assertEqual(patches[0].shape[-1] % 6, 0)
        torch.testing.assert_close(patches[0][..., -96:], b.transpose(1,2).reshape(-1,1,96))


if __name__ == "__main__":
    unittest.main()
