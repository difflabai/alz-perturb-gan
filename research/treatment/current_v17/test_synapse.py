"""Regression checks for the two external culture comparisons."""

import unittest

import numpy as np
import pandas as pd

from iteration_scope import local_imports

with local_imports():
    import synapse_eval as ev
    import synapse_other as background
    from synapse_eval import BAS, GREE, MAIN, MUST, K, P, lab, r
    from synapse_rank import chem, inf


class TestSynapses(unittest.TestCase):
    def test_controls(self):
        def check(a, b):
            return list(lab.combined(np.asarray(a), np.asarray(b)))

        cases = ["pass", "unknown", "fail"]
        self.assertEqual(check(cases, ["pass"] * 3), cases)
        self.assertEqual(check(["unknown"] * 3, cases), ["unknown", "unknown", "fail"])
        self.assertEqual(check(cases, ["fail"] * 3), ["fail"] * 3)

    def test_thresholds(self):
        rows = pd.DataFrame(
            {
                "chemical": list("ABCDEFG"),
                "culture": ["double"] * 4 + ["triple"] * 3,
                "dose_uM": 12.5,
                "map2": [30, 30, 29, 30, 30, 30, 30],
                "synapses": [30, 29, 30, 30, 30, 31, np.nan],
                "cux2": [0, 1, 2, -1, np.nan, np.nan, np.nan],
                "b3t": [0, 0, 0, 0, 0, -0.1, 2],
            }
        )
        t = lab.structural(rows)
        self.assertEqual(
            list(t.outcome), ["pass", "fail", "fail", "fail", "pass", "fail", "unknown"]
        )
        self.assertEqual(t.disagree.sum(), 4)
        self.assertEqual((t.negative_axon.sum(), t.negative_neurons.sum()), (1, 1))
        with self.assertRaises(ValueError):
            lab.structural(pd.concat([rows, rows]))
        with self.assertRaises(ValueError):
            lab.structural(rows.assign(culture="unassigned"))

    def test_injury(self):
        t = pd.DataFrame(
            {
                "weakest_mean": [0.25, 0.25, 0.249, 0.7],
                "weakest_half": [0.01, 0, 0.01, 0.1],
                "complete": [True, True, True, False],
                "phenotype_gate": [True, False, False, True],
            }
        )
        for s in lab.SCALES:
            for suffix, values in [
                ("_wells", [4, 5, 4, 3]),
                ("_half1", t.weakest_half),
                ("_half2", 0.5),
                ("_score", t.weakest_mean),
            ]:
                t[s + suffix] = values
        self.assertEqual(list(lab.validation(t)), ["pass", "fail", "fail", "unknown"])
        with self.assertRaises(AssertionError):
            lab.validation(t.assign(astrocytes_half1=-0.1))

    def test_stereochemistry_and_salts(self):
        self.assertNotEqual(
            inf.prep.parent("", "C[C@H](F)Cl"), inf.prep.parent("", "C[C@@H](F)Cl")
        )
        self.assertEqual(inf.prep.parent("ketorolac", "CCCCCC.NC(CO)(CO)CO"), "CCCCCC")
        with self.assertRaises(ValueError):
            inf.prep.parent("ketorolac", "CCC.CCC")
        self.assertEqual(len(inf.prep.frozen()[1]), 102)

    def test_holdout(self):
        groups = np.array([*range(41), 7, 14, 18])
        q, h, f, orig = [
            set(z) for _, z in chem.partition(groups, np.arange(41), np.arange(41, 44))
        ]
        self.assertTrue(q < h < f < orig)
        self.assertEqual(orig - f, {7, 14, 18})
        t = r.read(P / "training.csv")
        self.assertEqual(t[t.training.eq("full")].train.tolist(), [1132, 864])
        self.assertEqual(
            t[t.training.ne("all_data")][["shared_families", "overlap"]]
            .to_numpy()
            .sum(),
            0,
        )
        self.assertTrue((t.target_families == 88).all())

    def test_ties(self):
        x = pd.DataFrame(
            {
                "key": list("abcdefg"),
                "inchikey": list("gfedcba"),
                "name": list("abcdefg"),
                "family": list("abcdefg"),
                "foo": [6, 6, 6, 4, 2, 2, 2],
            }
        )
        q = r.ranking(x, "foo")
        np.testing.assert_allclose(q.share, [1] * 4 + [1 / 3] * 3)
        self.assertEqual(q[q.picked].iloc[-1].key, "g")
        with self.assertRaises(ValueError):
            r.ranking(x.assign(inchikey="dup"), "foo")
        with self.assertRaises(ValueError):
            r.ranking(x.assign(foo=np.nan), "foo")

    def test_group_uncertainty(self):
        counts = ev.draws(["one", "one", "two"])
        np.testing.assert_array_equal(counts[:, 0], counts[:, 1])
        self.assertTrue((counts[:, 1:].sum(axis=1) == 2).all())
        with self.assertRaises(ValueError):
            ev.draws(["one"] * 2)

    def test_conservative_decision(self):
        t = pd.DataFrame([{"method": MAIN, "positive": 5, "negative": 5, "unknown": 1}])
        p = pd.DataFrame({"versus": MUST, "minimum": [3, 2], "boot_low": [1, 0.001]})
        self.assertTrue(ev.decision(BAS, t, p)["advance_structure"])
        self.assertFalse(ev.decision(GREE, t, p)["advance_structure"])
        for x, y in [
            (t.assign(positive=4), p),
            (t.assign(negative=4), p),
            (t, p.assign(minimum=[1, 2])),
            (t, p.assign(boot_low=[1, 0])),
        ]:
            self.assertFalse(ev.decision(BAS, x, y)["advance_structure"])

    def test_rankings(self):
        _, o, _ = r.frozen()
        self.assertEqual(len(o), 10472)
        sizes = o.groupby(["source", "training", "pool", "method"]).picked.sum()
        self.assertTrue((sizes == K).all())
        counts = r.read(P / "decision.csv.gz").set_index("source")
        self.assertFalse(counts.passes_study.any())
        for src, stats in [(BAS, [0, 13, 39]), (GREE, [7, 39, 6])]:
            self.assertEqual(
                counts.loc[src, ["positive", "negative", "unknown"]].tolist(), stats
            )
        t = r.read(P / "evaluated.csv.gz")
        z = t[
            t.picked & (t.method == MAIN) & (t.pool == "all") & (t.training == "full")
        ]
        self.assertEqual(z[z.source == BAS].outcome.tolist(), ["unknown"] * 5)
        self.assertEqual(z[z.source == GREE].outcome.tolist(), ["fail"] * 5)
        self.assertEqual(z[z.key.eq("CHEMBL165")]["rank"].tolist(), [3, 5])

    def test_separate_screens(self):
        rows = pd.read_csv(P / "other_tests.csv")
        background.check_tau(rows)
        background.check_amyloid(rows)
        self.assertEqual(
            (int(rows.tau_pass.count()), int(rows.primary_pass.count())), (35, 32)
        )
        self.assertTrue(
            rows[rows.key.eq("CHEMBL165")][["tau_pass", "primary_pass"]]
            .isna()
            .all()
            .all()
        )
