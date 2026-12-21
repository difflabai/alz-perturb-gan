"""Validate both diagnostics against known distances and the recorded trial data."""

import unittest

import numpy as np
import torch

from iteration_scope import local_imports, require_local

with local_imports():
    import linked_distance as d
    import linked_distance_eval as e
require_local(d, e)


def example():
    return torch.tensor(
        [[0.1, 0.2], [0.3, 0.4], [0.5, 0.6], [0.7, 0.8]], dtype=torch.float32
    ).repeat_interleave(16, 0)


class Distances(unittest.TestCase):
    def test_exact(self):
        x = example()
        original = torch.cdist
        u, s, a = d.differences(x)
        self.assertEqual(float(s), 1.0)
        self.assertTrue(torch.equal(u, x))
        torch.testing.assert_close(
            a, torch.linalg.vector_norm(x[:, None] - x[None], dim=-1)
        )
        self.assertTrue(a[:16, :16].eq(0).all())
        result = d.initial(x)
        self.assertEqual(result["unique_first"], 4)
        self.assertAlmostEqual(
            result["direct_var"],
            x.var(dim=0, unbiased=False).mean().item() / 48,
            places=10,
        )
        self.assertIs(original, torch.cdist)
        with self.assertRaises(ValueError):
            d.differences(x[1:])
        with self.assertRaises(ValueError):
            d.Distance().cdist(x, x, p=1.0)

    def test_smoothing(self):
        z = np.array([[1.0, 1.0], [-1.0, -1.0]])
        w = np.array([0.5, 0.5])

        def draw(arm):
            return next(d.train_batches(z, w, arm, 22))

        original = next(d.a.batches(z, w, d.a.PRIMARY, 22))
        self.assertTrue(torch.equal(draw("direct"), original))
        self.assertTrue(torch.equal(draw("smooth"), draw("smooth")))
        self.assertFalse(torch.equal(draw("smooth"), original))
        noise = (draw("smooth") * np.sqrt(1 + d.SCALE**2) - original) / d.SCALE
        np.testing.assert_allclose(
            noise.numpy(),
            np.random.default_rng(17401 + 22).standard_normal((64, 2)),
            rtol=1e-6,
            atol=3e-6,
        )
        self.assertGreater((draw("unpaired").diff(dim=1).abs() > 1.0).sum().item(), 1)

    def test_coverage(self):
        x, f, m, b = d.frozen()
        self.assertEqual(len(b), len(list(d.tasks(x))))
        self.assertEqual(len(m), len(b) * len(d.TIMES))
        self.assertTrue(m.scale_calls.eq(0).all())
        with self.assertRaises(ValueError):
            d.verify(f.assign(support=0.5), m, b)
        with self.assertRaises(ValueError):
            d.verify(f, m.assign(local_calls=0), b)

    def test_scoring(self):
        p = d.read(d.OUT / "dist_predictions.csv")
        s = d.read(d.OUT / "dist_errors.csv").set_index("method")
        p = p[p.fold != "joint"]
        for arm in [
            e.MAIN,
            "direct_3000",
            "unpaired_3000",
            e.score.OLD,
            *e.score.SIMPLE,
        ]:
            val = (p[arm] - p.y).abs().groupby(p.key).mean().mean()
            self.assertAlmostEqual(val, s.at[arm, "mae"])
        np.testing.assert_allclose(
            p[e.MAIN], (p[e.MAIN + "_22"] + p[e.MAIN + "_251"]) / 2
        )
