"""Check the denominators and shared-well matching against elementary counts."""

import itertools
import unittest

import numpy as np
import pandas as pd

from comparison import METRICS, balance, components, delete, interval
from matched_wells import at_edge, describe, fresh, load, pairs, positions
from sources import ID, LABEL, STUDY, WELL, read


class TestSolvent(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.drug, cls.ctl = load()
        cls.main = read("groups.csv.gz")
        cls.inside = read("within.csv")

    def test_controls(self):
        self.assertTrue(at_edge("P11"))
        self.assertTrue(at_edge("B24"))
        self.assertFalse(at_edge("D03"))
        self.assertFalse(self.drug.merge(self.ctl, on=WELL).shape[0])
        self.assertEqual(self.ctl[LABEL].nunique(), 9 if STUDY == "alz" else 1)
        self.assertEqual(
            len(self.ctl), {"copd": 4087, "osteo": 1450, "alz": 1286}[STUDY]
        )
        self.assertEqual(
            int(self.ctl.hit.sum()), {"copd": 2, "osteo": 0, "alz": 73}[STUDY]
        )
        self.assertEqual(
            self.drug[self.drug.selection != "other"].key.nunique(),
            len(read("../equal_repeats/testing.csv").query("high_uM != ''")),
        )

    def test_included(self):
        a = read("included.csv.gz")
        self.assertEqual(len(a), len(self.drug))
        self.assertFalse(a.duplicated(ID).any())
        q = self.main[self.main["mode"].eq("Main")]
        self.assertEqual(q.n.sum(), a.reason.eq("Included").sum())
        self.assertTrue(q.group.is_unique and q.shared.ge(4).all())
        self.assertEqual(
            len(read("single.csv")), len(self.drug[self.drug.within & self.drug.hit])
        )
        earlier = read("../repeat_pattern/by_label.csv")
        self.assertEqual(set(earlier[earlier.pair].key), set(read("selected.csv").key))

    def test_exhaustive(self):
        # Compute every qualifying treated pair and solvent pair directly.
        c = positions(self.ctl)
        v = self.drug.set_index(ID).hit.to_dict()
        info = self.drug.set_index(ID)[["rna_well", LABEL]].to_dict()
        for row in self.main[self.main["mode"].eq("Main")].itertuples():
            pl = row.plates.split("|")
            w = row.locations.split("|")
            self.assertEqual(sorted(set.intersection(*(set(c[p]) for p in pl))), w)
            self.assertNotIn(row.rna_well, w)
            inputs = [(row.key, row.pert_dose, p) for p in pl]
            self.assertTrue(
                all(
                    info[LABEL][i] == row.cell_mfc_name
                    and info["rna_well"][i] == row.rna_well
                    for i in inputs
                )
            )
            truth = np.mean(
                [v[i] and v[j] for i, j in itertools.combinations(inputs, 2)]
            )
            expected = np.mean(
                [
                    c[i][a][1] and c[j][a][1]
                    for a in w
                    for i, j in itertools.combinations(pl, 2)
                ]
            )
            self.assertAlmostEqual(row.repeat, truth)
            self.assertAlmostEqual(row.repeat_control, expected)
            self.assertAlmostEqual(row.repeat_diff, truth - expected)

    def test_position_dependence(self):
        v = np.array([[1, 0, 0, 0], [1, 0, 0, 0], [0, 1, 0, 0]], float)
        a = np.stack([v, v, v], axis=2)
        t = describe(np.ones((3, 3)), a, {})
        self.assertAlmostEqual(t["repeat_control"], 1 / 12)
        self.assertAlmostEqual(t["repeat_diff"], 11 / 12)
        self.assertAlmostEqual(fresh(v), 1 / 16)
        self.assertAlmostEqual(pairs(2, 3), 1 / 3)
        self.assertEqual(t["controls_with_two"], 1)
        self.assertEqual(t["controls_as_high"], 1)
        self.assertEqual(t["controls_as_many"], 0)
        self.assertTrue(t["independent"] < t["repeat_control"])

    def test_weighting_and_blocks(self):
        a = components(["p|r", "q|s", "p|z", "r|s", "a|b"])
        self.assertEqual(len(set(a.values())), 2)
        self.assertEqual(a["q"], a["z"])
        self.assertNotEqual(a["q"], a["b"])
        df = pd.DataFrame(
            {
                "key": ["a"] * 4 + ["b"],
                "pert_dose": [2, 2, 2, 3, 5],
                "group": [1, 1, 2, 3, 4],
                "plates": ["p|q", "q|r", "t|y", "z|a", "p|s"],
            }
        )
        g = balance(df)
        np.testing.assert_allclose(g.mass, [1 / 8, 1 / 8, 1 / 4, 1 / 2, 1])
        self.assertEqual(g.block.iloc[0], g.block.iloc[-1])
        a = pd.DataFrame({k: [1.0, 3.0] for k in METRICS})
        a["mass"] = [1.0, 2.0]
        np.testing.assert_allclose(delete(a)[:, 0], [1.5, 1.0])
        np.testing.assert_allclose(interval(a)[:, 0], [1.0, 1.5])
        self.assertTrue(np.isnan(interval(a.iloc[:1])).all())

    def test_effects_and_lists(self):
        q = read("coverage.csv")
        a = q[(q.panel == "Within blood estimate") & q["mode"].eq("Main")].iloc[0]
        g = balance(self.main[self.main["mode"].eq("Main") & self.main.within])
        self.assertAlmostEqual(float(a["repeat"]), np.average(g.repeat, weights=g.mass))
        n = self.inside[self.inside.hits.ge(2)].key.nunique()
        self.assertEqual(n, {"copd": 0, "osteo": 1, "alz": 3}[STUDY])
        self.assertFalse(read("selected.csv").agreed_and_clear.any())
        d = read("choices.csv")
        s = read("rankings.csv")
        self.assertTrue(d.groupby("method").key.nunique().eq(10).all())
        self.assertEqual(s[s.method == "First"].lower.item(), 0.0)
        for rec in s.itertuples():
            self.assertAlmostEqual(rec.upper - rec.lower, 2 * rec.missing_unique / 10)
            if rec.complete:
                self.assertAlmostEqual(float(rec.gap), rec.lower)


if __name__ == "__main__":
    unittest.main()
