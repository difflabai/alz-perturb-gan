"""Tests for family leakage, matched grids, endpoints and held predictions."""

import unittest

import numpy as np
import pandas as pd

from compare import classify, paired
from display import ANY, MISSING, NEW, PAIR
from features import SIZES, blocks, inputs
from panels import CODE, GROUP, INDEX, TIMES, clean, read
from score import GEN, check, common


class Checks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        check()
        cls.w = inputs()
        cls.t = common()

    def test_no_leakage(self):
        self.assertEqual(self.t.key.nunique(), 282)
        self.assertEqual(self.t.family.nunique(), 233)
        self.assertFalse(self.w.duplicated(INDEX).any())
        z = self.w
        self.assertTrue(
            z[z.role.eq("listed")][["target_" + ch for ch in CODE]].isna().all().all()
        )
        for label in SIZES:
            seen = set()
            for a, b in blocks(z, label):
                self.assertFalse(set(z[a].family) & set(z[b].family))
                self.assertFalse(set(z[a].key) & set(z[b].key))
                self.assertEqual(set(z[a].role), {"development"})
                self.assertFalse(seen & set(z[b].key))
                seen.update(z[b].key)
            self.assertTrue(set(self.t.key) <= seen)

    def test_mask(self):
        a = read("early_ids.csv.gz")
        b = read("late_ids.csv.gz")
        self.assertTrue(a[~a.role.eq("development")].hours.isin([8, 16]).all())
        self.assertTrue(b.hours.isin([24, 32, 40]).all())
        self.assertFalse(b.role.eq("development").any())
        self.assertFalse(set(a[a.role.eq("development")].spid) & set(b.spid))
        self.assertEqual(b.key.nunique(), 310)
        self.assertEqual(b.spid.nunique(), 479)
        for x in [a, b]:
            self.assertTrue(x.observations.eq(1 + x.ids.str.count(r"\|")).all())
            self.assertTrue(x.reading.between(x.minimum, x.maximum).all())
            self.assertTrue(x.original.eq(x.plates.gt(0)).all())

    def test_grid(self):
        z = read("representatives.csv.gz")
        self.assertFalse(z.duplicated(GROUP).any())
        self.assertTrue(z.fold_difference.le(1.25).all())
        np.testing.assert_allclose(
            z.fold_difference, np.maximum(z.level / z.band, z.band / z.level)
        )
        self.assertEqual(z[z.band.eq(3.1)].key.nunique(), 475)
        self.assertTrue(z.endpoints.eq(24).all())
        a = read("controls.csv")
        self.assertTrue(a.nominal.eq(24).all())
        self.assertEqual(a.use.sum(), 20)
        self.assertTrue(a.hours.gt(0).eq(a.use).all())

    def test_boundaries(self):
        a = pd.DataFrame(
            {
                ch + "_" + str(t): [v, v, v]
                for ch in CODE
                for t, v in zip(TIMES, [29, 29, 29, 30, 30], strict=True)
            }
        )
        a.loc[1, "hg_8"] = 30
        a.loc[2, "hg_40"] = 29
        z = classify(a, 30)
        self.assertEqual(z.hg_new.tolist(), [True, False, False])
        self.assertEqual(z.hg_late.tolist(), [True, True, False])
        self.assertEqual(z.h_both.tolist(), [True, True, False])
        self.assertEqual(z.h_bothnew.tolist(), [True, False, False])
        self.assertFalse(classify(a, 50)["new"].any())

    def test_separation(self):
        a = pd.DataFrame(
            {"key": ["a"] * 4, "spid": ["1", "2", "1", "2"], "level": [1, 2, 1.99, 4]}
        )
        self.assertEqual(paired(a), {("a", "2")})
        y = read("readings.csv.gz")
        z = y[y.level.le(y.floor)]
        self.assertEqual(PAIR, {k for k, i in paired(z)})

        def is_pair(r):
            return len(r) > 1 and r["level"].max() >= 2 * r["level"].min()

        expected = set()
        for ch in CODE:
            v = z[
                z[ch + "_8"].lt(30)
                & z[ch + "_16"].lt(30)
                & z[ch + "_32"].ge(30)
                & z[ch + "_40"].ge(30)
            ]
            expected |= {k for (k, sid), g in v.groupby(["key", "spid"]) if is_pair(g)}
        self.assertEqual(NEW, expected)
        self.assertTrue(NEW <= ANY <= PAIR)
        self.assertEqual(MISSING, set(z[z.result.eq("Too little data")].key) & PAIR)

    def test_loss(self):
        v = read("scores.csv.gz")
        f = read("predictions_100.csv.gz")
        for code in CODE:
            g = self.t
            ref = 0.5 * (clean(g[code + "_32"]) + clean(g[code + "_40"]))
            a = f[f.endpoint.eq(code)].sort_values(GROUP, ignore_index=True)
            self.assertTrue(a[INDEX].equals(g[INDEX]))
            step = v[v.scope.eq("all") & v.endpoint.eq(code)].set_index("method")
            for m in ["Carry 16", "Ridge early", "Ridge all", "Tree early", "Carry 24"]:
                x = clean(g[code + "_24"]) if m == "Carry 24" else a[m]
                e = ((x - ref) ** 2).groupby(a.key).mean().mean()
                self.assertAlmostEqual(step.loc[m, "mse"], e, places=12)
            self.assertLess(step.loc["Carry 24", "mse"], step.loc["Ridge early", "mse"])
            self.assertLess(step.loc["Ridge early", "mse"], step.loc["Carry 16", "mse"])
            self.assertTrue(
                step.loc[GEN, "mse"].gt(2 * step.loc["Ridge early", "mse"]).all()
            )

    def test_rankings(self):
        q = read("rankings.csv.gz")
        self.assertTrue(q.picked.eq(10).all())
        self.assertTrue(q.hits.le(q.warnings).all())
        for r in q.itertuples():
            self.assertEqual(len(set(r.keys.split("|"))), 10)
            self.assertEqual(
                0 if pd.isna(r.found) else len(set(r.found.split("|"))), r.hits
            )
        x = q[q.scope.eq("all") & q.method.eq("Carry 24")]
        self.assertEqual(x.hits.sum(), 39)
        self.assertEqual(len(set("|".join(x.found).split("|"))), 29)
        self.assertEqual(q[q.scope.eq("blood") & q.method.isin(GEN)].hits.sum(), 0)

    def test_plan_limits(self):
        q = read("plans.csv")
        x = q[q.paired]
        self.assertTrue(x.high.le(x.required).all())
        self.assertTrue(x.low.mul(2).le(x.high).all())
        self.assertTrue(x.distance.le(x.tolerance).all())
        self.assertFalse(x.any_repeat.any())
        self.assertFalse(x[x.tolerance.eq(1.25)].any_late.any())

    def test_identity(self):
        q = read("gene_links.csv.gz")
        v = q[q.within_floor]
        self.assertTrue(v.level.le(v.floor).all())
        self.assertTrue(v.pert_dose.le(v.floor).all())
        self.assertTrue(q.n.ge(2).all())
        self.assertTrue(q.distance.le(1.25).all())
        self.assertFalse(q.exact.any())
        self.assertFalse((v.rna & v.late).any())
        u = read("growth_links.csv.gz")
        self.assertEqual(len(u[["key", "original"]].drop_duplicates()), 583)
        self.assertEqual(len(u[u.exact][["key", "original"]].drop_duplicates()), 273)


if __name__ == "__main__":
    unittest.main()
