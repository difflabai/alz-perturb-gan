"""Data-free tests for post-fit diagnostics and marker controls."""

from __future__ import annotations

import tempfile
import unittest
from math import comb
from pathlib import Path
from unittest.mock import patch

import h5py
import numpy as np
import torch

import detection
import diagnostics as d
import external as ex
import marker_checks as mc
import psychad_source as source
import scale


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


class CacheTests(unittest.TestCase):
    def test_covariance(self):
        x = (
            torch.randn(51, 5, generator=torch.Generator().manual_seed(11)).double()
            + 100
        )
        stat = scale.Moments(5)
        for block in x.split(7):
            stat.add(block)
        torch.testing.assert_close(stat.covariance(), torch.cov(x.T, correction=0))
        torch.testing.assert_close(stat.mean, x.mean(0))
        with self.assertRaises(ValueError):
            stat.add(x[:1, :3])

    def test_roundtrip(self):
        with tempfile.TemporaryDirectory() as dst:
            path = Path(dst)
            module = torch.nn.Identity().eval()
            x = torch.tensor([[0.3, 0.8], [1.0, 1.5], [0.25, 0.0]])
            with self.assertRaises(ValueError):
                scale.cache([x], module, 4, 2, path, "split", "encoder")
            self.assertFalse((path / "manifest.json").exists())
            scale.cache(x.split(2), module, 3, 2, path, "split", "encoder")
            table = scale.open_checked(path, "split", "encoder")
            np.testing.assert_equal(table, x.half().numpy())
            with self.assertRaises(ValueError):
                scale.open_checked(path, "split", "wrong")
            with (path / "latent.npy").open("ab") as f:
                f.write(b"bad")
            with self.assertRaises(ValueError):
                scale.open_checked(path, "split", "encoder")

    def test_export_pins(self):
        def write(path, compressed):
            with h5py.File(path, "w") as f:
                x = f.create_group("X")
                x.attrs["encoding-type"] = "csr_matrix"
                x.attrs["shape"] = [1, 2]
                for k, v in [
                    ("indptr", [0, 2]),
                    ("indices", [0, 1]),
                    ("data", [3.0, 2.0]),
                ]:
                    x.create_dataset(k, data=v, compression=compressed)
                f.create_group("obs").create_dataset("diagnosis", data=[b"normal"])
                f.create_group("var").create_dataset("name", data=[b"X", b"Y"])

        with tempfile.TemporaryDirectory() as d:
            a, b = [Path(d) / n for n in ("raw.h5", "zip.h5")]
            write(a, None)
            write(b, "gzip")
            digest = source.decoded_sha(a)
            with patch.object(source, "CONTENT_SHA", digest):
                self.assertEqual(source.verify(b), b)
                with h5py.File(b, "r+") as f:
                    f["X/data"][0] = 2.0
                with self.assertRaises(ValueError):
                    source.verify(b)
                with h5py.File(b, "r+") as f:
                    f["X/data"][0] = 3.0
                    f["obs/diagnosis"][0] = b"other"
                with self.assertRaises(ValueError):
                    source.verify(b)


if __name__ == "__main__":
    unittest.main()
