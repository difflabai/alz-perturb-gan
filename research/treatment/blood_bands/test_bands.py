"""Exact dose, cluster, leakage and bookkeeping checks."""

import unittest
from types import SimpleNamespace

import numpy as np

from cohort import STUDY, first, in_band, local, selective
from display import verify as verify_chart
from judge import codes, rate, solvent_units, verify


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.a, cls.p = verify()

    def testLimits(self):
        self.assertTrue(in_band(0.25, 0.5, 0.25))
        self.assertFalse(in_band(0.249, 0.5, 0.25))
        self.assertFalse(in_band(0.25, 0.501, 0.25))

    def testNoReuse(self):
        a = SimpleNamespace(sources="a|b")
        self.assertIsNone(first(a, SimpleNamespace(sources="b|a")))
        self.assertEqual(first(a, SimpleNamespace(sources="a|b")), (0, 1, 0, 1))
        for r in self.a.itertuples():
            self.assertFalse({r.s1, r.s2} & {r.t1, r.t2})
            self.assertTrue(r.d1 > 0 and r.d2 > 0)
            self.assertTrue(r.f1 <= 1 and r.f2 <= 1)
            if r.set == "Primary":
                self.assertTrue(in_band(r.f1, r.f2, 0.25))
            if r.set == "Exact":
                self.assertEqual(r.d1, r.d2)

    def testCoverage(self):
        a = self.a
        x = local("lookup.csv")
        self.assertTrue(x[["left_id", "right_id"]].duplicated().sum() == 0)
        self.assertEqual(
            x.match.eq("New").sum(), {"copd": 285, "osteo": 591, "alz": 0}[STUDY]
        )
        self.assertEqual(len(x), {"copd": 1051, "osteo": 1254, "alz": 27}[STUDY])
        exact = a[a.set.eq("Exact")]
        primary = a[a.set.eq("Primary") & a.swap.eq(0)]
        ids = set(zip(exact.left, exact.right))
        for r in primary.itertuples():
            self.assertEqual(r.new, (r.left, r.right) not in ids)
        verify_chart()

    def testReversal(self):
        t = self.a
        z = local("outcomes.csv.gz").join(t)
        old = z[z.set.eq("Primary") & z.swap.eq(0)]
        rev = z[z.set.eq("Primary") & z.swap.eq(3)]
        np.testing.assert_array_equal(old.first_left, rev.second_left)
        np.testing.assert_array_equal(old.first_right, rev.second_right)
        np.testing.assert_array_equal(old.second_left, rev.first_left)
        np.testing.assert_array_equal(old.second_right, rev.first_right)
        w = codes(old, ["left", "right"])
        p = self.p.Raw.loc[old.index].to_numpy()
        y = old.actual.to_numpy()
        self.assertAlmostEqual(rate(w, p, y, 25), rate(w, -p, -y, 25))
        self.assertAlmostEqual(rate(w, p, np.zeros_like(y), 25), 0.5)

    def testDrugFree(self):
        t = self.a
        u = t[t.set.eq("Primary") & t.swap.eq(0)]
        opts, links = solvent_units(u)
        n = sum(
            len(opts[a]) > 0 and len(opts[b]) > 0 for a, b in zip(links[1], links[2])
        )
        q = local("background.csv")
        self.assertEqual(n, q.iloc[0].eligible)
        self.assertEqual(len(local("draws.csv.gz")), len(q) * 1000)
        self.assertTrue(q.at_least.between(0, 1).all())

    def testBothMeasurements(self):
        v = local("individual.csv")
        self.assertFalse(v.both_distinct_growth.any())
        g = local("growth_sources.csv")
        if STUDY == "osteo":
            h = g[g.key.eq("CHEMBL1201746") & g.dose.astype(str).eq("0.625")]
            self.assertEqual(set(h.screen), {"PRISM", "earlier PRISM"})
            self.assertEqual(len(set(h.decision)), 2)
        r = local("ranges.csv")
        x = r[
            (r.scope == "Primary") & r.panel.eq("Models") & r.method.isin(selective.PG)
        ]
        self.assertEqual(len(x), 4)
        self.assertFalse(x.beats_simple.all())


if __name__ == "__main__":
    unittest.main()
