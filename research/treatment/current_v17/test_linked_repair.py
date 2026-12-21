"""Check selection, mass and agreement with the original forecasts."""

import unittest

import numpy as np
import pandas as pd
import torch

from iteration_scope import local_imports, require_local

with local_imports():
    import linked_repair as r
    import linked_repair_eval as e
require_local(r, e)


class Audit(unittest.TestCase):
    def test_collinear(self):
        z = np.array([[-2.0, 2.0], [-1.0, 1.0], [1.0, -1.0], [2.0, -2.0]])
        w = np.ones(4) / 4
        s = r.slices(z, w)
        np.testing.assert_allclose(s, r.slices(np.repeat(z, 8, axis=0)))
        np.testing.assert_allclose(s, r.slices(z[::-1], w[::-1]))
        np.testing.assert_allclose(s[:, 0], np.sort(np.repeat(z[:, 0], 64)))
        self.assertGreater(np.abs(r.slices(z[:, ::-1] * [1, -1], w) - s).mean(), 0.1)
        with self.assertRaises(ValueError):
            r.slices(z, w * 2)

    def test_product(self):
        z = np.array([[0.0, 0.0], [1.0, 1.0], [1.0, 0.0]])
        w = np.array([0.5, 0.25, 0.25])
        a, b = r.geometry(z, w, True)
        self.assertEqual(len(b), 9)
        self.assertAlmostEqual(b.sum(), 1.0)
        np.testing.assert_allclose(b @ a, w @ z)
        self.assertAlmostEqual(b @ a.prod(axis=1), np.prod(w @ z))
        self.assertNotAlmostEqual(w @ z.prod(axis=1), np.prod(w @ z))

    def test_choice(self):
        x = dict.fromkeys(r.TIMES, 1.0)
        self.assertEqual(r.choice(x), min(x))
        x[max(x)] = 0
        self.assertEqual(r.choice(x), max(x))
        x.pop(max(x))
        with self.assertRaises(ValueError):
            r.choice(x)

    def test_no_outcome(self):
        with self.assertRaises(ValueError):
            r.predict(pd.DataFrame({"x": [1.0], "y": [0.0]}), [0, 0], [1, 1], {})

    def test_leaky(self):
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(22)
            a = r.make_model(22, "v17")
            torch.random.default_generator.manual_seed(22)
            b = r.make_model(22, "leaky")
            for left, right in [(a.G, b.G), (a.D, b.D)]:
                self.assertEqual(
                    sum(isinstance(x, torch.nn.LeakyReLU) for x in right), 2
                )
                for x, y in zip(left.parameters(), right.parameters(), strict=True):
                    self.assertTrue(torch.equal(x, y))
            self.assertIsInstance(b.G[-1], torch.nn.Linear)

    def test_receipt(self):
        x, f, d = r.frozen()
        self.assertEqual(len(d), len(r.TIMES) * len(list(r.tasks(x))))
        self.assertTrue((d.groupby(r.GROUP).selected.sum() == 1).all())
        with self.assertRaises(ValueError):
            r.verify(f, d.assign(selected=False))

    def test_predictions(self):
        x = r.a.panel()
        s = r.read(r.OUT / "repair_predictions.csv").astype({"fold": str})
        frame = s[s.fold != "joint"]
        self.assertEqual(set(frame.trial), set(x.trial))
        self.assertEqual(len(frame), len(x))
        np.testing.assert_allclose(
            s[e.MAIN], 0.5 * (s[e.MAIN + "_22"] + s[e.MAIN + "_251"])
        )
        study = r.read(r.OUT / "repair_errors.csv")
        for method in [e.MAIN, e.OLD, *e.SIMPLE]:
            value = (frame[method] - frame.y).abs().groupby(frame.key).mean().mean()
            self.assertAlmostEqual(
                study[(study.scope == "full") & (study.method == method)].mae.item(),
                value,
            )
