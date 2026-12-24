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

import audit
import detection
import diagnostics as d
import encoder
import external as ex
import geometry
import marker_checks as mc
import pairing
import permuted_teacher as teacher
import psychad_source as source
import scale
import stages
import tissue_check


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


class StageTests(unittest.TestCase):
    def test_assignment_diagnostic(self):
        y = np.arange(4)[:, None].astype(float)
        labels = np.repeat(np.arange(4), [2, 3, 4, 5])
        groups = np.bincount(labels)
        example = y[labels]
        values, losses = stages.parts(y, example, labels, groups)
        stats = stages.aggregate("perfect", values, losses)
        self.assertAlmostEqual(stats["profile_rmse"], 0.0)
        self.assertAlmostEqual(stats["gain_using_stage_pct"], 100.0)
        self.assertAlmostEqual(stats["stage_cosine"], 1.0)
        self.assertEqual(stats["permutations_as_good"], 0)
        blind = stages.aggregate("blind", *stages.parts(y * 0, example, labels, groups))
        self.assertAlmostEqual(blind["gain_using_stage_pct"], 0.0)
        self.assertIsNone(blind["stage_cosine"])
        self.assertEqual(blind["permutations_as_good"], 23)
        reverse = stages.aggregate(
            "inverse", *stages.parts(y[::-1], example, labels, groups)
        )
        self.assertLess(reverse["gain_using_stage_pct"], 0.0)
        self.assertAlmostEqual(reverse["stage_cosine"], -1.0)

    def test_gram_permutations(self):
        rng = np.random.default_rng(121)
        x, y = rng.normal(size=(2, 12, 80))
        tr = np.stack([rng.permutation(np.arange(12) % 4) for _ in range(9)])
        te = np.stack([rng.permutation(np.arange(12) % 4) for _ in range(9)])
        n = np.array([4, 5, 9, 19])
        errors = stages.permuted_error(x, y, tr, te, n)
        for i, (a, b) in enumerate(zip(tr, te)):
            pred = stages.group_average(x, a)
            mean = x.mean(0)
            for tag, z in enumerate((pred[b], mean)):
                truth = ((z - y) ** 2).mean(1) / (4 * n[b])
                self.assertAlmostEqual(errors[tag, i], truth.sum())

    def test_permutation_linkage(self):
        labels = np.arange(12) % 4
        ids = np.arange(12)
        chunks = []
        for i in range(3):
            t = ids // 4 == i
            chunks.append(
                {
                    "tr_id": ids[~t],
                    "te_id": ids[t],
                    "tr_stage": labels[~t],
                    "te_stage": labels[t],
                }
            )
        parts = list(stages.split_labels(chunks, 100))
        for j, (tr, te) in enumerate(parts):
            np.testing.assert_equal(np.sort(te, 1), np.tile(np.arange(4), (101, 1)))
            np.testing.assert_equal(
                tr, np.column_stack([v[1] for i, v in enumerate(parts) if i != j])
            )
        self.assertTrue((parts[0][1][1:] != parts[0][1][0]).any())

    def test_donor_shrinkage(self):
        labels = np.arange(16) % 4
        signal = np.eye(4)[labels]
        w, x = stages.shrink(signal, labels)
        self.assertAlmostEqual(w, 1.0)
        np.testing.assert_allclose(x, np.eye(4))
        w, _ = stages.shrink(np.zeros_like(signal), labels)
        self.assertEqual(w, 0.0)
        with self.assertRaises(ValueError):
            stages.shrink(signal[:4], labels[:4])


class PairingTests(unittest.TestCase):
    def test_replay(self):
        with patch.object(encoder, "WARMUP", 2), patch.object(encoder, "BATCH", 48):
            x = torch.randn(99, 60, generator=torch.Generator().manual_seed(24))
            donor = np.arange(99) % 5
            main = encoder.fit(x, donor, seed=601, arm="jepa", steps=5)
            ref = teacher.replay(x, donor, seed=601, shuffle=False, steps=5)
            q = teacher.replay(x, donor, seed=601, shuffle=True, steps=5)
            self.assertEqual(q["diagnostics"]["changed"], 144)
            for k in ("init_hash", "warm_hash", "final_hash"):
                self.assertEqual(main["diagnostics"][k], ref["diagnostics"][k])
            a, b = main["diagnostics"], q["diagnostics"]
            self.assertEqual(a["warm_hash"], b["warm_hash"])
            self.assertNotEqual(a["final_hash"], b["final_hash"])
            torch.testing.assert_close(
                main["transform"], ref["transform"], rtol=0, atol=0
            )

    def test_unique_cells(self):
        rng = np.random.default_rng(20)
        ids = np.repeat(np.arange(60), 3)
        ix = teacher.unrelated(ids, rng)
        self.assertEqual(sorted(ix), list(range(len(ids))))
        self.assertTrue(np.all(ids[ix] != ids))
        with self.assertRaises(ValueError):
            teacher.unrelated(np.array([1, 1, 1, 2]), rng)

    def test_halves(self):
        rng = np.random.default_rng(12)
        raw = rng.poisson(1.5, (27, 30)).astype(np.float32)
        a, b = pairing.halve(raw, rng)
        np.testing.assert_array_equal(a + b, raw)
        self.assertTrue(np.all((a >= 0) & (b >= 0)))
        ok = np.arange(27) > 0
        donor, cell_type = np.arange(27) % 2, np.arange(27) % 3
        idx = pairing.match(raw.sum(1), donor, cell_type, ok, rng)
        self.assertTrue(0 < len(idx) == len(set(idx)) and 0 not in idx)
        for k in (donor, cell_type):
            np.testing.assert_array_equal(k[idx[::2]], k[idx[1::2]])

    def test_accuracy(self):
        x = torch.eye(8)
        people = np.repeat([0, 1], [2, 6])
        correct = pairing.score_pair(x, x, people, 2)
        np.testing.assert_array_equal(correct[:, :2], np.ones((2, 2)))
        same = pairing.score_pair(x, torch.ones_like(x), people, 2)
        self.assertTrue((same[:, 0] == 0.5).all())
        mixed = pairing.score_pair(x, x[torch.arange(len(x)) ^ 1], people, 2)
        self.assertTrue((mixed[:, 0] == 0).all())
        scores = {k: np.tile(same, (4, 1)) for k in pairing.ROLES}
        labels = np.repeat(np.arange(4), 2)
        with patch.object(pairing, "N_BOOT", 100):
            self.assertFalse(pairing.summary(scores, labels)["passes_pairing_check"])
            scores["jepa"] = np.tile(correct, (4, 1))
            self.assertTrue(pairing.summary(scores, labels)["passes_pairing_check"])

    def test_counts(self):
        cm = np.eye(7, dtype=int)
        cm[2, 5] = 1
        x = tissue_check.f1(cm.tolist())
        self.assertEqual(x[0], 1)
        self.assertAlmostEqual(x[2], 2 / 3)
        self.assertAlmostEqual(x[5], 2 / 3)
        with self.assertRaises(ValueError):
            tissue_check.f1(cm[:-1].tolist())


class ProjectionTests(unittest.TestCase):
    def test_known_orthogonal_components(self):
        basis = geometry.basis([[1, 3], [1, 3], [0, 5]])
        parts = geometry.split_error([[2, 0, 1], [3, -3, 0]], basis)
        np.testing.assert_allclose(parts, [[5 / 3, 1, 2 / 3], [6, 0, 6]], atol=1e-12)
        with self.assertRaises(ValueError):
            geometry.basis([[1, 1], [2, 2], [3, 3]])

    def test_null_space_preserves_frozen_map(self):
        rng = np.random.default_rng(67)
        net = encoder.make_net(150).double().eval()
        w = net[0].weight.detach().numpy()
        q = geometry.basis(w.T)
        x, delta = rng.standard_normal((2, 10, 150))
        orthogonal = delta - (delta @ q) @ q.T
        self.assertGreater(np.linalg.norm(orthogonal), 1)
        with torch.no_grad():
            torch.testing.assert_close(
                net(torch.from_numpy(x)),
                net(torch.from_numpy(x + orthogonal)),
                atol=1e-10,
                rtol=1e-10,
            )

    def test_paired_recalculation(self):
        errors = {"a": [1] * 12, "b": [4] * 12, "c": [16] * 12}
        stage = np.array([0] * 2 + [1] * 4 + [2] * 3 + [3] * 3)
        means, rows = audit.compare(errors, stage)
        self.assertEqual(means, {"a": 1, "b": 2, "c": 4})
        self.assertEqual([r["gain_pct"] for r in rows], [50, 75, 50])
        self.assertTrue(
            all(r["people_improved"] == 12 and r["hi"] == r["lo"] for r in rows)
        )
        with self.assertRaises(ValueError):
            audit.compare(errors, stage * 0)

    def test_sample_moments(self):
        x = np.array([[1.0], [2.0], [3.0], [6.0]])
        people = geometry.donor_moments(x, np.array([1, 0, 1, 0]))
        np.testing.assert_allclose(people[:, :, 0], [[4, 2], [2, 1]])
        batched = geometry.features(x.reshape(2, 2, 1), np.ones((1, 2)))
        np.testing.assert_allclose(
            geometry.moments(batched)[:, :, 0], [[1.5, 0.5], [4.5, 1.5]]
        )

    def test_ties_and_unequal_donor_sizes(self):
        stats = geometry.detection(np.tri(5, 5, k=0), (2, 4))
        z = {"ref": np.zeros(7)}
        geometry.add_counts(
            z, "ref", stats, np.array([0.5, 0.125, 0.125, 0.125, 0.125])
        )
        np.testing.assert_allclose(z["ref"], [5, 1, 1, 1, 2.25, 0.5, 0.125])


if __name__ == "__main__":
    unittest.main()
