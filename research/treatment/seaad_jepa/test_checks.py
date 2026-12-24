"""Data-free tests for post-fit diagnostics and marker controls."""

from __future__ import annotations

import unittest
from math import comb
from unittest.mock import patch

import numpy as np
import torch

import detection
import diagnostics as d
import external as ex
import marker_checks as mc


class ExternalTests(unittest.TestCase):
    def test_rate_and_intensity(self):
        # Five detected molecules. One donor has three nuclei, the other only one.
        table = ex.donor_table(
            np.array([0, 0, 0, 1]),
            np.array([0.0, 1.0, 2.0, 2.0]),
            np.array([500.0, 500.0, 1500.0, 250.0]),
        )
        np.testing.assert_allclose(table["detected"], [2 / 3, 1])
        np.testing.assert_allclose(table["bulk"], [12, 80])
        a, b = table["log"]
        q = mc.product(2 / 3, 1, a, b)
        self.assertAlmostEqual(sum(q.values()), a - b)
        self.assertAlmostEqual(q["frequency"], -1 / 3 * (a * 1.5 + b) / 2)
        self.assertAlmostEqual(q["intensity"], 5 / 6 * (a * 1.5 - b))
        self.assertEqual(mc.product(0, 0.1, 0, 0.5)["unassigned"], -0.5)
        with self.assertRaises(ValueError):
            ex.donor_table(np.array([0]), np.array([1]), np.array([0]))

    def test_without_replacement(self):
        n = np.repeat(np.array([5, 10, 15]), 6)
        k = np.tile(np.arange(6), 3)
        for depth in [1, 3, 5]:
            y = detection.probability(n, k, depth)
            expected = [1 - comb(a - b, depth) / comb(a, depth) for a, b in zip(n, k)]
            np.testing.assert_allclose(y, expected, atol=1e-14)
        with self.assertRaises(ValueError):
            detection.probability(n, k, 10)

    def test_aggregation(self):
        z = np.stack(
            [np.array([0.1, 0.2, 0.3, 0.4]), np.array([0.2, 0.4, 0.6, 0.8])], 1
        )
        stage = np.array([0, 1, 2, 3, 3, 3])
        x = z[stage]
        u = x.copy()
        u[0, 0] = 0.6
        row = detection.describe("cv", "pca", 0, z, x, u, stage)
        self.assertAlmostEqual(row["held_detection_mae"], 0.125)
        self.assertAlmostEqual(row["frequency"], 0.6)
        self.assertAlmostEqual(row["intensity"], 0)

    def test_pairing(self):
        g = np.array(["Alzheimer", "control"] * 4)
        sex = np.array(["x"] * 4 + ["y"] * 4)
        depth = np.array([100.0, 500.0, 500.0, 102.0, 300.0, 300.0, 1000.0, 1500.0])
        a, b = ex.match_depth(g, sex, depth)
        self.assertEqual(set(zip(a, b)), {(0, 3), (2, 1), (4, 5)})
        with patch.object(ex, "N_BOOT", 200):
            lo, hi = ex.boot(depth[a] + 2, depth[a], paired=True)
            self.assertAlmostEqual(lo, 2.0)
            self.assertAlmostEqual(hi, 2.0)

    def test_references(self):
        m = np.array(["a", "b", "c", "a", "d", "e"])
        y = np.array([1.0, 1.0, 1.0, 1.0, 1.0, 0.0])
        ix, _ = mc.match_panel(m, 2, y, y, n=2)
        np.testing.assert_equal(ix, [1, 4])
        c = np.arange(16) < 10
        sex = np.array(["x", "y"] * 8)
        ref, t = mc.split_controls(c, sex)
        self.assertEqual((ref.sum(), t.sum()), (4, 6))
        np.testing.assert_equal(ref | t, c)
        self.assertFalse(any(ref & t))


class MaskChecks(unittest.TestCase):
    def test_matches(self):
        group = np.repeat([0, 1, 2], [2, 4, 7])
        p = d.shift(group, np.random.default_rng(10))
        self.assertEqual(sorted(p), list(range(len(group))))
        self.assertFalse(any(p == np.arange(len(p))))
        np.testing.assert_equal(group[p], group)
        with self.assertRaises(ValueError):
            d.shift(np.array([0, 1, 1]), np.random.default_rng(10))

    def test_common_mask(self):
        x = torch.eye(12)
        index = np.repeat(np.arange(4), 3)
        a, b = [d.representation(x, "0", lambda z: z, index) for _ in range(2)]
        self.assertEqual(a, b)
        self.assertEqual(a["other_cell"], 0.0)
        self.assertEqual(a["gap"], a["closer"])
        self.assertGreater(a["gap"], 0.0)
        same = d.representation(x, "0", lambda z: torch.ones_like(z), index)
        self.assertAlmostEqual(same["gap"], 0.0)

    def test_confusion(self):
        ids = np.repeat([0, 1], [3, 1])
        right = np.array([1, 1, 1, 2])
        got = np.ones_like(right)
        cm = d.classify(right, got, ids)
        s = d.classification_summary("0", [cm])
        self.assertEqual(s["accuracy"], 0.75)
        self.assertEqual(s["mean_donor_accuracy"], 0.5)
        self.assertEqual(s["macro_recall"], 0.5)
        self.assertEqual(s["mean_donor_tv"], 0.5)


if __name__ == "__main__":
    unittest.main()
