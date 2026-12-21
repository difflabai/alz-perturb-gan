"""Synthetic controls and invariants for the reverse search."""

import unittest

import numpy as np
import pandas as pd

from iteration_scope import local_imports, require_local

with local_imports():
    import inverse_coverage as cover
    import inverse_eval as grade
    import inverse_match as match
    import inverse_model as m
    import inverse_rank as r
    import inverse_tissue as tissue
require_local(m, r, tissue, match, grade, cover)


class RetrievalTest(unittest.TestCase):
    def test_clip_scale(self):
        y = np.array([[-100, -0.3, 0.1, 1, 1, 1, 2, 9], [1, 3, 1, -1, 2, 2, -3, -1]])
        z, b = m.norm_rows(y)
        tiny, _ = m.norm_rows(1e-15 * y)
        np.testing.assert_allclose(z, tiny, atol=1e-12)
        np.testing.assert_allclose(z.std(1), [1, 1])
        self.assertFalse(b.any())
        self.assertEqual(z[0, 0], -2)
        self.assertGreater(z[1, 0], 0)
        s, u = m.norm_rows(np.array([[0.0] * 20, [1.0] + [0.0] * 19]))
        self.assertTrue(u.all())
        np.testing.assert_array_equal(s[0], 0)
        self.assertEqual(s[1, 0], 2)
        with self.assertRaises(ValueError):
            m.norm_rows([[1, np.nan]])

    def test_inputs(self):
        g = ["g2", "A_AT", "g2", "A-B.3", "C"]
        z, d = m.ordered([[7, 1, 18, -1, 0]], g, ["A-B", "G2", "A", "NA"])
        self.assertEqual(d["unused"], 2)
        self.assertEqual(d["matched"], 2)
        self.assertTrue(z[0, 0] < 0 < z[0, 2])
        self.assertEqual(z[0, 3], 0)
        self.assertEqual(z[0, 1], 0)
        with self.assertRaises(ValueError):
            m.ordered([[1, 2, 3]], g, ["A"])
        with self.assertRaises(ValueError):
            m.ordered([[7, 1, 18, -1, 0]], g, ["A", "S", "T"])

    def test_training_scale(self):
        x = np.array([[0, 1], [2, 1], [3, 6], [7, 6], [999, 99]])
        w = np.array([[0.5, 0.5, 0, 0, 0], [0, 0, 0.5, 0.5, 0]])
        np.testing.assert_allclose(tissue.denom(x, w), [np.sqrt(5), 1])
        with self.assertRaises(AssertionError):
            tissue.denom(x, w * 2)

    def test_logits(self):
        z = np.array([[4.0, 1.0, 0], [2.0, 2.0, 2], [0.0, 2.0, 2.0]])
        i, j = np.triu_indices(3, 1)
        a = match.identify(z, i, j)
        np.testing.assert_array_equal(a, [1, 1, 0.5])
        np.testing.assert_array_equal(match.identify(-z, i, j), 1 - a)
        np.testing.assert_array_equal(
            match.identify(z + np.array([[40], [1], [9]]) + [200, 1, 20], i, j), a
        )

    def test_parent(self):
        net = object.__new__(m.Retrieval)
        net.audit = {}
        net.genes = pd.Index(["A", "B"])
        net.drugs = pd.Index(["1", "2", "3"])
        net.meta = pd.DataFrame({"key": ["K", "A", "A"], "pert_id": ["1", "2", "3"]})
        net.groups = net.meta.groupby("key").pert_id.agg(tuple)
        net.raw = lambda m: np.array([[1.0, 4.0, 6.0]])
        y = net.predict([[-1, 1]], ["A", "B"], ["A", "K"], "a")
        np.testing.assert_array_equal(y, [[5, 1]])
        with self.assertRaises(ValueError):
            net.predict([[-1, 1]], ["A", "B"], ["B"], "b")

    def test_coverage(self):
        raw = pd.DataFrame({"pert_id": ["3", "9"], "inchi_key": ["A", "K"]})
        lib = pd.DataFrame({"pert_id": ["3"], "key": ["A"]})
        self.assertEqual(cover.reason("A", ["3"], raw, lib, raw), "Mapped")
        self.assertEqual(cover.reason("A", ["2"], raw, lib, raw), "No output class")
        self.assertEqual(cover.reason("K", ["9"], raw, lib, raw), "Unresolved parent")
        self.assertEqual(cover.reason("C", ["9"], raw, lib, raw), "Connectivity only")

    def test_lists(self):
        a = pd.Series([1, 3, 3])
        b = pd.Series([-1, 0, 1])
        np.testing.assert_allclose(r.pair(a, b), [1 / 3, 0.75, 11 / 12])
        with self.assertRaises(ValueError):
            r.pair(a, b.iloc[::-1])
        q = pd.DataFrame(
            {
                "id": list("abc"),
                "key": list("bac"),
                "name": list("abc"),
                "family": list("abc"),
                "block": "1",
            }
        )
        z = r.selected(q, {"m": pd.Series([1, 1, 0])}, "lab", 1)
        self.assertEqual(z[z.chosen].id.item(), "b")
        self.assertEqual(z[z.chosen].tied.item(), 2)
        z = r.selected(q, {"m": pd.Series([1, 1, 0])}, "rna", 1)
        self.assertEqual(z[z.chosen].id.item(), "a")

    def test_missing(self):
        t = pd.DataFrame(
            {
                "id": list("abc"),
                "family": list("abb"),
                "outcome": ["unknown", "pass", "unknown"],
                "block": "A",
            }
        )
        a = grade.compare(t.iloc[:2], t.iloc[[0, 2]])
        self.assertEqual((a["worst"], a["gain"], a["best"], a["shared"]), (0, 1, 1, 1))
        b = grade.compare(t, t)
        self.assertEqual((b["lower"], b["upper"]), (0, 0))
        with self.assertRaises(ValueError):
            grade.compare(t, t.iloc[:2])


if __name__ == "__main__":
    unittest.main()
