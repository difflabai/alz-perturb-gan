"""Known answers for matching, unit selection, control subtraction and uncertainty."""

import json
import unittest

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.stats import spearmanr

import spin_direction as sd
import spin_observe as obs
import spin_score as sc
import spin_stress as stress
import spin_train as st
from spin_screen import ROOT, aliases, load, parent_name


class Matrix(dict):
    def __init__(self, x):
        z = csr_matrix(x, dtype=float)
        super().__init__(indices=z.indices, data=z.data, indptr=z.indptr)
        self.attrs = {"encoding-type": "csr_matrix", "shape": z.shape}


class Counts(unittest.TestCase):
    def test_parent_names(self):
        self.assertEqual(
            parent_name(" Test drug  dihydrochloride MONOHYDRATE "), "Test drug"
        )
        self.assertEqual(parent_name("Sodium compound"), "Sodium compound")
        self.assertEqual(parent_name("Drug phosphate 2"), "Drug phosphate 2")
        self.assertEqual(parent_name("Drug hydrate group"), "Drug hydrate group")
        self.assertEqual(parent_name("Compound" + " hydrate" * 3000), "Compound")
        self.assertIn(
            "testcompound", aliases("Test Compound (ABC-01) disodium hydrate")
        )
        self.assertIn("abc01", aliases("Test Compound (ABC-01) disodium hydrate"))

    def test_sparse_blocks(self):
        x = np.arange(45).reshape(9, 5) * 10000000
        x[::2, 1] = 0
        x[1] = 0
        g = np.array([1, 2, -1, 1, 0, -1, 0, 1, 2])
        for block in (1, 2, 4, 20):
            y = obs.aggregate(Matrix(x), g, 4, block)
            self.assertEqual(y.dtype, np.int64)
            np.testing.assert_array_equal(y, [x[g == i].sum(0) for i in range(4)])
        with self.assertRaises(ValueError):
            obs.aggregate(Matrix(x + 0.1), g, 4)
        with self.assertRaises(ValueError):
            obs.aggregate(Matrix(x), g, 2)
        with self.assertRaises(ValueError):
            obs.aggregate(Matrix(-x), g, 3)

    def test_control_then_equal_well(self):
        t = pd.DataFrame(
            {
                "control": [1, 1, 1, 1, 0, 0, 0, 0],
                "marker": [1, 1, 1, 0, 1, 1, 1, 1],
                "arm": ["x", "x", "y", "other", "x", "x", "y", "x"],
                "half": [0, 1, 1, 1, -1, -1, -1, -1],
                "inchikey": [""] * 4 + ["b", "b", "a", "a"],
                "batch": ["X", "X", "Y", "Z", "X", "X", "Y", "X"],
                "myeloid": [23, 28, 77, 33, 60, 28, 67, 19],
            }
        )
        t.control = t.control.astype(bool)
        x = np.array(
            [
                [1, 2, 0],
                [5, 2, 3],
                [20, 4, 2],
                [111, 0, 0],
                [4, 4, 1],
                [1, 2, 0],
                [4, 4, 1],
                [111, 0, 0],
            ]
        )
        names = pd.Index(["a", "b"], name="inchikey")

        def log(v):
            return np.log2(1 + 1e6 * v[:2] / v.sum())

        i, labels, y = obs.contrast(t, x, [0, 1], names, "stimulated")
        np.testing.assert_array_equal(i, [0, 1])
        np.testing.assert_array_equal(labels.wells, [1, 2])
        np.testing.assert_array_equal(labels.minimum_controls, [77, 51])
        expect = (log(x[4]) + log(x[5])) / 2
        np.testing.assert_allclose(
            y, [log(x[6]) - log(x[2]), expect - log(x[0] + x[1])]
        )
        i, labels, y = obs.contrast(t, x, [0, 1], names, "first")
        np.testing.assert_array_equal(i, [1])
        np.testing.assert_allclose(y[0], expect - log(x[0]))
        with self.assertRaises(ValueError):
            obs.contrast(t, x, [0, 1], pd.Index(["a", "missing"]), "stimulated")

        t.loc[2, "arm"] = "x"
        with self.assertRaisesRegex(ValueError, "Ambiguous"):
            obs.contrast(t, x, [0, 1], names, "stimulated")

    def test_lines_have_equal_weight(self):
        labels = pd.DataFrame(
            {
                "sig_id": list("abcde"),
                "inchikey": list("oooqq"),
                "cell_iname": list("xxyzz"),
                "row": range(5),
            }
        )
        x = np.random.default_rng(321).normal(size=(5, 12))
        out = st.lincs(labels, x, pd.Index(["q", "o"]))
        u = st.UNIT(x)
        np.testing.assert_allclose(out, st.UNIT([u[3] + u[4], u[0] + u[1] + 2 * u[2]]))
        with self.assertRaises(ValueError):
            st.lincs(labels, x, pd.Index(["o", "o"]))

    def test_no_test_centering(self):
        rng = np.random.default_rng(15)
        a = rng.normal(size=(12, 9))
        obs = rng.normal(size=(3, 12, 9))
        x = rng.normal(size=(4, 9))
        ref = st.transform(a, obs, x)
        x[1:] *= 55
        for k, y in st.transform(a, obs, x).items():
            np.testing.assert_allclose(y[0], ref[k][0])
            np.testing.assert_allclose(np.linalg.norm(y, axis=1), 1.0)


class Ranking(unittest.TestCase):
    def test_ties_and_margin(self):
        x = np.stack([np.eye(3), np.ones((3, 3))], axis=-1)
        np.testing.assert_allclose(st.votes(x)[:, :, 1], 0)
        z = sc.win_rates(st.votes(x))
        np.testing.assert_allclose(z[:, :, 0], np.eye(3) * 0.75 + 0.25)
        np.testing.assert_allclose(z[:, :, 1], 0.5)
        margins = st.margin(st.votes(x)[None])
        np.testing.assert_allclose(margins[..., 0], 0.75)
        np.testing.assert_allclose(margins[..., 1], 0)
        with self.assertRaises(ValueError):
            sc.win_rates(x[1:])

    def test_block_permutation(self):
        t = pd.DataFrame({"batch": ["A"] * 3 + ["B"] * 4 + ["A|B", "C", "C"]})
        x = np.eye(len(t))
        self.assertEqual(stress.exact(t, x), (7, 1.0, 1, 144))
        self.assertEqual(stress.exact(t, 0 * x), (7, 0.5, 144, 144))
        np.testing.assert_allclose(stress.credit(x, [0, 1, 3]), 1)

    def test_signed_direction(self):
        a = np.array([1, 2, 4, 5])
        np.testing.assert_allclose(
            sd.opposition(np.stack([2 * a + 1, -a + 2]), a), [-1, 1]
        )
        t = pd.DataFrame({"batch": ["B"] * 3 + ["D"] * 5})
        x = np.array([1, 3, 2, 1, 1, 3, 2, 0])[:, None]
        y = np.arange(8)[:, None]
        self.assertAlmostEqual(sd.rho(x, y)[0], spearmanr(x[:, 0], y[:, 0]).statistic)
        groups = sd.batch_ids(t)
        r, p = sd.grouped(np.hstack([x, x]), np.hstack([y, y]), groups, 999)
        self.assertAlmostEqual(
            r[0],
            sum(len(i) * spearmanr(x[i, 0], y[i, 0]).statistic for i in groups)
            / len(t),
        )
        self.assertEqual(p[0], p[1])
        self.assertAlmostEqual(
            sd.grouped(y, y, groups, 9999)[1][0], 1 / 720, delta=0.0015
        )
        self.assertEqual(sd.grouped(y, -y, groups, 999)[1][0], 1.0)
        self.assertTrue(np.isnan(sd.grouped(y, y * 0, groups, 10)[1][0]))

    def test_paired_winners(self):
        t = load("by_drug.csv.gz")
        main = t[t.condition.eq(obs.MAIN) & t.cohort.eq(st.COHORT)]
        self.assertEqual(len(main), 128)
        self.assertEqual(main.family.nunique(), 101)
        self.assertEqual(main.inchikey.nunique(), 128)
        self.assertEqual(main.wells.sum(), 131)
        self.assertEqual(main.cells.sum(), 26394)
        report = load("scores.csv")
        for method in [*st.NAMES, *st.RIVALS, "search", "forced"]:
            row = report[
                (report.method == method)
                & report.condition.eq(obs.MAIN)
                & report.cohort.eq(st.COHORT)
            ].iloc[0]
            self.assertAlmostEqual(main[method].mean(), row.win)
        self.assertEqual(len(t[t.condition.eq("batch") & t.cohort.eq(st.COHORT)]), 125)

    def test_held_out_families(self):
        tr = load("train.csv")
        drugs = load("test.csv")
        self.assertFalse(set(tr[tr.training].family) & set(drugs.family))
        self.assertEqual(tr.training.sum(), 86)
        self.assertEqual(len(drugs), 166)
        self.assertEqual(drugs.test.sum(), 128)
        self.assertEqual(drugs.previous.sum(), 16)
        folds = load("folds.csv")
        self.assertEqual(folds.groupby("family").fold.nunique().max(), 1)
        for _, rows in folds.groupby("size"):
            self.assertEqual(rows.groupby("family").included.nunique().max(), 1)
        w = st.locked()
        np.testing.assert_allclose(w[list(st.NAMES)].sum(axis=1), 1)
        self.assertTrue((w[list(st.NAMES)] >= 0).all(axis=None))
        self.assertEqual(w.groupby("size").method.nunique().min(), 32)

    def test_published_calls(self):
        a = load("direction_drugs.csv")
        for _, x in a.groupby(["cohort", "axis"]):
            self.assertEqual(len(x), 16)
            names = [n + str(i) for n in sd.LABS for i in range(1, 4)] + [
                "first",
                "second",
            ]
            self.assertTrue(x[names].gt(0).all(axis=1).equals(x.consistent))
            self.assertFalse(x.level_and_response.any())
        v = sd.decision(load("direction.csv"))
        self.assertFalse(v[v.source == "prediction"].agrees.any())
        r = json.loads((ROOT / "decision.json").read_text())
        self.assertFalse(r["credit_search"])


if __name__ == "__main__":
    unittest.main()
