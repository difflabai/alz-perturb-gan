"""Reproducibility and boundary tests for the public protein comparison."""

import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

from binding import direction, summarize
from common import LINE, STUDY, load, read
from consistency import selected
from diagnostic import Product, repair
from panel import (
    GEN,
    MEAS,
    NEW,
    SLOTS,
    data,
    get_inputs,
    omitted,
    permute,
    shared,
    swapped,
    transform,
)
from score_links import bags, band, result
from summaries import TYPES, aggregate, matched, score
from supplement_score import verified


class Sources(unittest.TestCase):
    def test_sign(self):
        self.assertEqual(
            [
                direction(x)
                for x in (
                    "INHIBITOR",
                    "BLOCKER",
                    "ANTAGONIST",
                    "AGONIST",
                    "ACTIVATOR",
                    "BINDER",
                    "OTHER",
                )
            ],
            [-1, -1, -1, 1, 1, 0, 0],
        )

    def test_thresholds(self):
        raw = pd.DataFrame(
            [
                ("k", "p", kind, doc, val)
                for kind in ("Ki", "Kd", "IC50")
                for doc, val in [("a", 1), ("a", 3), ("b", 20 if kind == "Ki" else 18)]
            ],
            columns=["key", "target", "kind", "document", "nM"],
        )
        with patch(
            "binding.peaks",
            return_value=pd.DataFrame(
                {"key": ["k"], "min_uM": [0.018], "max_uM": [0.040]}
            ),
        ):
            t = summarize(raw)
        self.assertEqual(t.documents.tolist(), [2] * 3)
        self.assertEqual(t.min_nM.tolist(), [2.0] * 3)
        self.assertEqual(t.loc[t.kind.eq("Ki"), "spread10"].item(), 1)
        self.assertEqual(selected(t).kind.tolist(), ["Kd"])
        self.assertTrue(selected(t.assign(documents=1)).empty)
        self.assertTrue(selected(t.assign(min_meets_all=0)).empty)

    def test_unique(self):
        meta = pd.DataFrame(
            [
                (
                    "x" + str(i),
                    s,
                    "a|b" if i == 5 else "b",
                    TYPES["oe"],
                    "L",
                    "G",
                    96 if i != 3 else 24,
                    0 if i == 4 else 1,
                )
                for i, s in enumerate("abbcdef")
            ],
            columns=[
                "sig_id",
                "stamp",
                "det_wells",
                "pert_type",
                "cell_iname",
                "cmap_name",
                "pert_time",
                "qc_pass",
            ],
        )
        valid, n = matched(meta, "oe", list("abcdeff"))
        self.assertEqual(valid.reference.tolist(), ["a"])
        self.assertEqual(n["usable"], 1)
        # Reject a row whose exact ID and reconstructed ID point to different entries.
        self.assertTrue(matched(meta, "oe", ["x0", "a"])[0].empty)

    def test_score(self):
        axis = [[1, 2, 3], [3, 2, 1]]
        np.testing.assert_allclose(score([[3, 4, 5]], axis), [[-1, 1]])
        with self.assertRaises(ValueError):
            score([[0, 0, 0]], axis)

    def test_equal_lines(self):
        z = pd.DataFrame(
            [
                ("xpr", "A", s, d, d * 2, str(i))
                for i, (s, d) in enumerate(
                    [("line1", 1)] * 20 + [("line2", 5), (LINE, 99)]
                )
            ],
            columns=["archive", "gene", "line", "direct", "generated", "sig_id"],
        )
        _, _, a = aggregate(z)
        self.assertEqual(a.proxy.item(), 3)
        self.assertEqual(a.local.item(), 99)
        _, _, a = aggregate(z[z.line.ne("line2")])
        self.assertTrue(a.proxy.isna().all())


class Training(unittest.TestCase):
    def test_splits(self):
        a, b = get_inputs()
        self.assertFalse(set(a.family) & set(b.family))
        self.assertFalse(set(a.inchikey) & set(b.inchikey))
        self.assertFalse({"direct", "all", "first", "repeat", "growth", "cut"} & set(b))
        self.assertEqual(len(SLOTS), 16)

    def test_neighbors(self):
        a = pd.DataFrame(
            {
                "family": list("aabbcd"),
                "fold": [1, 1, 2, 2, 3, 4],
                "direct": [100, 100, 3, 1, 8, -55],
                "sets": ["A:+1"] * 5 + ["A:-1"],
            }
        )
        z = pd.DataFrame(
            {
                "family": ["a", "b", "f", "h"],
                "fold": [9, 1, 1, 9],
                "sets": ["A:+1"] * 3 + ["B:+1"],
            }
        )
        n = shared(a, z)
        np.testing.assert_allclose(n[:3], [[5, 2], [8, 1], [5, 2]])
        self.assertTrue(np.isnan(n[-1, 0]))
        with self.assertRaises(ValueError):
            data(a, z)

    def test_zeroes(self):
        x = np.zeros((4, 16))
        x[:, 13] = np.nan
        x[:, 0] = [0, 1, 2, 3]
        t = np.full((2, 16), 10.0)
        t[1, 0] = np.nan
        p = transform(x, t)
        self.assertTrue((p[:, 1:] == 0).all())
        self.assertAlmostEqual(p[1, 0], 0.0)
        self.assertAlmostEqual(p[0, 0], np.tanh(8.5 / np.std(x[:, 0])))

    def test_swaps(self):
        a = np.arange(32).reshape(2, 16)
        b = swapped(a)
        np.testing.assert_array_equal(b[:, GEN], a[:, MEAS])
        self.assertEqual(np.sum(b != a), 8)
        np.testing.assert_array_equal(omitted(a)[:, :12], a[:, :12])
        self.assertFalse(omitted(a)[:, 12:].any())

    def test_shuffle(self):
        a, _ = get_inputs()
        z = permute(a, np.random.default_rng(8))
        self.assertTrue(
            a[["key", "direct", "family"]].equals(z[["key", "direct", "family"]])
        )
        self.assertTrue(a["count"].clip(upper=3).equals(z["count"].clip(upper=3)))
        self.assertFalse(a.sets.equals(z.sets))
        self.assertEqual(sorted(a[NEW[0]].dropna()), sorted(z[NEW[0]].dropna()))


class Recovery(unittest.TestCase):
    def test_identity(self):
        tracker = Product()
        a = torch.eye(16)[None]
        v = tracker.bmm(a, a.transpose(1, 2)) + 0.001 * torch.eye(16)
        self.assertTrue(torch.equal(tracker.factor(v), torch.linalg.cholesky(v)))
        self.assertFalse(tracker.log)

    def test_precision(self):
        tracker = Product()
        a = torch.full((1, 16, 16), 1000.0, requires_grad=True)
        g = tracker.bmm(a, a.transpose(1, 2))
        v = (g + g.transpose(1, 2)) * 0.5 + 0.001 * torch.eye(16)
        self.assertTrue(torch.equal(g, v))
        with self.assertRaises(torch.linalg.LinAlgError):
            torch.linalg.cholesky(v)
        L = tracker.factor(v)
        L.square().sum().backward()
        self.assertTrue(torch.isfinite(a.grad).all())
        self.assertEqual(L.dtype, a.dtype)
        self.assertEqual(tracker.log[0]["unchanged_diagonals"], 16)
        self.assertLess(tracker.log[0]["error_after"], 1e-6)
        with self.assertRaises(torch.linalg.LinAlgError):
            tracker.factor(-v)

    def test_scope(self):
        import particlegan._unified_v17.prior as m

        old = m._whitened_burg_pullback_v17
        orig = torch.linalg.cholesky
        with repair():
            self.assertIsNot(old, m._whitened_burg_pullback_v17)
            self.assertIs(orig, torch.linalg.cholesky)
        self.assertIs(old, m._whitened_burg_pullback_v17)

    def test_first_exception(self):
        t = read("attempts.csv")
        r = read("repairs.csv")
        for (method, seed), d in r.groupby(["method", "seed"]):
            err = t[t.method.eq(method) & t.seed.eq(seed) & t.failure.notna()].failure
            self.assertEqual(
                err.item(), "Numerical failure at step " + str(d.step.min())
            )
            self.assertTrue(d.step.is_unique)
            self.assertTrue(d.failed.between(1, 64).all())
        self.assertEqual(
            r.groupby(["method", "seed"]).ngroups, load("extra_lock.json")["missing"]
        )


class Comparisons(unittest.TestCase):
    def test_families(self):
        draw = bags(np.array(list("aabbc")), 300)
        self.assertTrue((draw[:, 0] == draw[:, 1]).all())
        self.assertTrue((draw[:, [0, 2, 4]].sum(axis=1) == 3).all())
        self.assertEqual(band(np.ones(5), draw, True), (1.0, 1.0, 1.0))
        self.assertEqual(band(np.zeros(5), draw, False), (0.0, 0.0, 0.0))

    def test_orders(self):
        t, p, r = verified()
        self.assertTrue(p.index.equals(t.index))
        self.assertEqual(len(r), len(p.columns) + 33)
        with self.assertRaises(ValueError):
            result("none", t, [t.key.iloc[0]] * 10, "dup")
        with self.assertRaises(ValueError):
            result("none", t, list(t.key[:9]), "short")
        self.assertEqual(
            t.repeat.sum(),
            t.passed_clear.sum() + t.passed_warning.sum() + t.passed_missing.sum(),
        )

    def test_totals(self):
        c = read("completed.csv")
        self.assertTrue((c.groupby(["group", "seed"]).size() == 5).all())
        self.assertTrue((c.difference == c.hits - c.reference_hits).all())
        self.assertTrue((c.lower <= c.upper).all())
        m = read("performance.csv")
        self.assertTrue((m.repeats == m.clear + m.warning + m.unknown).all())

    def test_position(self):
        a = read("coverage.csv").query("incomplete==1")
        self.assertTrue((a.all_checks <= a.directional_stable).all())
        for key in [
            "same_protein",
            "multiple",
            "binding",
            "parent_only",
            "publications",
        ]:
            self.assertTrue((a.all_checks <= a[key]).all())
        p = read("plan_check.csv")
        self.assertEqual(
            set(p.loc[p.strict.eq(1), "name"]),
            {"imatinib"} if STUDY == "alz" else set(),
        )


if __name__ == "__main__":
    unittest.main()
