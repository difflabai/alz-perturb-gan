import unittest
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd

import survival_base as b
import survival_chart as c
import survival_eval as e
import survival_names as names
import survival_other as other


class Survival(unittest.TestCase):
    def test_boundary(self):
        x = pd.DataFrame(
            {
                "maximum": [30, 30.1, 31, np.nan],
                "viability1": [-2, -1, -1.2, -2],
                "viability2": 0,
                "tau1": [-2, -3, -3, -3],
                "tau2": -3,
                "low": 0.5,
                "high": 0.49,
            }
        )
        w = b.assays(x)
        self.assertEqual(w.both.tolist()[:3], [False, False, True])
        self.assertTrue(pd.isna(w.both.iloc[-1]))
        self.assertEqual(w.tau.tolist(), [False, True, True, True])
        self.assertFalse(w.low_warning.any())
        z = other.classify(w.assign(mtt=[-5, 30, 50, 50.1]))
        self.assertEqual(
            z.earlier_status.tolist(), ["Other", "Other", "Both", "Unknown"]
        )
        self.assertEqual(z.over50.sum(), 1)
        self.assertEqual(z.over30.sum(), 2)

    def test_missing_neuron(self):
        x = e.data().iloc[:3].copy()
        x.loc[x.index[0], "tau1"] = np.nan
        with self.assertRaisesRegex(ValueError, "Missing neuron"):
            b.assays(x)

    def test_linked_family(self):
        x = pd.DataFrame(
            {
                "key": list("abc"),
                "family": ["i", "i", "j"],
                "earlier": [True, False, False],
                "maximum": 19,
                "strict": True,
                "unchanged_bone": True,
            }
        )
        self.assertEqual(b.population(x).independent.tolist(), [False, False, True])

    def test_weighted_median(self):
        u = pd.DataFrame({"family": list("aaabbc"), "survival": [7, 2, 3, 8, 12, 9]})
        a, b, n = e.median_range(u, 201)
        draw = np.random.default_rng(e.SEED).multinomial(3, np.ones(3) / 3, 201)
        ref = [
            np.median(np.repeat(u.survival, row[[0, 0, 0, 1, 1, 2]])) for row in draw
        ]
        np.testing.assert_allclose([a, b], np.quantile(ref, [0.025, 0.975]))
        self.assertEqual(n, 201)
        self.assertEqual(e.median_range(u.iloc[:3], 200)[2], 0)

    def test_missing_families_not_negative(self):
        w = e.data()
        t = w[w.maximum.isna()]
        self.assertTrue(t.both.isna().all())
        self.assertEqual(e.gaps(t, "both", 101), {})
        self.assertEqual(len(t), 317)

    def test_reserved(self):
        w = e.data()
        h = b.table(b.P / "external_check.csv")
        self.assertEqual(
            c.counts(w, h),
            [
                ("Both", 9, 7),
                ("Bone only", 7, 1),
                ("Neuron only", 11, 0),
                ("Neither", 94, 1),
            ],
        )
        x = w.copy()
        x.loc[x.independent, "family"] = x.family[x.earlier].iloc[0]
        with self.assertRaisesRegex(ValueError, "families"):
            c.counts(x, h)
        self.assertEqual(c.chart(), c.OUT.read_text())
        self.assertEqual(ET.fromstring(c.chart()).attrib["role"], "img")

    def test_decision(self):
        q = b.table(b.P / "tests.csv")
        self.assertTrue(e.decision(q)["validation_warranted"])
        q.loc[q.rule.eq("both"), "very_low_families"] = 1
        self.assertFalse(e.decision(q)["validation_warranted"])

    def test_external_names(self):
        x = e.data()
        for name in [
            "Quinine Sulfate",
            "Thyroxin",
            "Triptolide",
            "Gentian Violet",
            "Erythromycin Esolate",
        ]:
            self.assertNotIn("key", names.match(x, name))
        self.assertEqual(names.match(x, "Ouabain")["reason"], "direct")
        self.assertEqual(names.match(x, "Amiodarone")["reason"], "variant")

    def test_original_budget(self):
        x = b.table(b.P / "earlier.csv")
        self.assertEqual(len(x), 15)
        self.assertTrue(x.selected.eq(20).all())
        self.assertTrue((x.missing + x.n).eq(20).all())
