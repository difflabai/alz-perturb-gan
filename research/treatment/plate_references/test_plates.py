"""Invariants for the hidden plate check, uncertainty and source selection."""

import unittest
from types import SimpleNamespace

import numpy as np
import pandas as pd

from catalog import SEEDS, STUDY, SWAPS, read
from display import rows
from freeze import substituted
from inputs import io, weights
from judge import count, simulated, unblind
from layout import Graph, pick


class Tests(unittest.TestCase):
    def test_hidden_is_never_a_bridge(self):
        refs = {"dev1": ["hold", "1", "2"], "dev2": ["hold", "3"]}
        g = Graph(refs, "hold")
        self.assertEqual(set(g.index), {"1", "2"})
        data = {("dev1", 10, "1"): np.full(4, 2), ("dev1", 10, "2"): np.full(4, 6)}
        v = g.solve(10, data)
        np.testing.assert_allclose(v["1"], -np.ones(4))
        np.testing.assert_allclose(v["2"], np.ones(4))
        self.assertNotIn("hold", v)
        self.assertEqual(len(Graph(refs, "").index), 4)

    def test_choose_exclusive(self):
        p = SimpleNamespace(controls=4, cell="x")
        bad = SimpleNamespace(controls=3, cell="x")
        g = Graph({"r": ["a", "b", "c", "d"]}, "h")
        a = {"a": p, "b": p, "h": p, "d": bad}
        b = {"b": p, "c": p, "h": p}
        self.assertEqual(pick([a, b], "h", g, "x"), ("a", "c"))
        self.assertIsNone(pick([a, b], "h", g, "y"))

    def test_equal_drugs(self):
        a = pd.DataFrame(
            {"left": ["a", "a", "a"], "right": ["b", "c", "c"], "dose": [1, 1, 2]}
        )
        np.testing.assert_allclose(weights(a), [1.25, 0.75, 1])

    def test_joint_draw(self):
        t = pd.DataFrame(
            {"left_family": ["a", "b", "a"], "right_family": ["b", "a", "c"]}
        )
        z = np.array([[0.1, 0.7], [0.7, 0.1], [0.5, 0.5]])
        v = simulated(t, np.ones(3), z, "family", n_draws=7)
        np.testing.assert_allclose(v[:, 0], v[:, 1])
        self.assertGreater(v[:, 0].std(), 0)

    def test_substitution(self):
        x = np.arange(32, dtype=float).reshape(2, 16)
        w = np.arange(16, dtype=float)
        y = x.copy()
        for i, j in SWAPS.items():
            y[:, i] = x[:, j]
        np.testing.assert_allclose(x @ substituted(w), y @ w)

    def test_archive(self):
        a, p, x = unblind()
        self.assertTrue((a.held.ne(a.a) & a.held.ne(a.b) & a.a.ne(a.b)).all())
        self.assertTrue(a.left_family.ne(a.right_family).all())
        self.assertTrue(p.index.equals(x.index))
        self.assertTrue((p["Coin flip"] == 0).all())
        for s in SEEDS:
            self.assertIn(f"ParticleGAN 1200 / {s}", p)
        q = io("unpaired")
        self.assertTrue(
            set(zip(q.left, q.right, q.dose)).isdisjoint(zip(a.left, a.right, a.dose))
        )
        n = count(q[q.fit & q.clear])["pairs"]
        self.assertEqual(n, {"copd": 382, "osteo": 37, "alz": 0}[STUDY])
        self.assertEqual(rows()[-1][0], count(a[a.fit & a.clear])["drugs"])
        results = read("plate_references/comparison.csv")
        self.assertEqual(len(results), 48)
        self.assertTrue(results.percent_correct.between(0, 100).all())


if __name__ == "__main__":
    unittest.main()
