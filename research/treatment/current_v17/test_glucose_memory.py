"""Check arm identification, trial-specific tests, change direction and uncertainty."""

import unittest

import numpy as np
from scipy.stats import ttest_ind_from_stats

from iteration_scope import local_imports

with local_imports():
    import glucose_memory as g


class Tests(unittest.TestCase):
    def test_arms(self):
        arms = [{"id": i, "title": k} for i, k in enumerate(list(g.LABEL)[:4])]
        labels = g.labels(g.EMPA, arms)
        self.assertEqual(labels[0], g.I)
        self.assertEqual(labels[1], g.E)
        with self.assertRaises(ValueError):
            g.labels(g.EMPA, arms[:-1])
        with self.assertRaises(ValueError):
            g.labels(g.EMPA, arms + [arms[1]])

    def test_welch(self):
        a = g.welch([1, 1.2], [3.5, 4.6], [12, 8], [-1, 1])
        ref = ttest_ind_from_stats(1, 3.5, 12, 1.2, 4.6, 8, equal_var=False)
        self.assertAlmostEqual(a["p"], ref.pvalue)
        self.assertAlmostEqual(a["estimate"], 0.2)
        self.assertLess(a["low"], 0)
        self.assertGreater(a["high"], 0)

    def test_invalid(self):
        for y, s, n, k in [
            ([1, 1], [1, 1], [1, 2], [1, -1]),
            ([1, 2], [1, 1], [3, 2], [1, 1]),
            ([1, 2], [0, 0], [3, 2], [1, -1]),
            ([np.nan, 1], [2, 2], [4, 4], [1, -1]),
        ]:
            with self.assertRaises(ValueError):
                g.welch(y, s, n, k)

    def test_orthogonal_assignment(self):
        y, s, n = [1, 2, 6, 4], [1] * 4, [10] * 4
        q = [g.welch(y, s, n, c)["estimate"] for c in g.CONTRAST.values()]
        self.assertEqual(q, [-1, 2, 0.5, 3])

    def test_unknown_people(self):
        a = g.bounds([1, 2], [4, 4], [4, 5], [1, -1], 5)
        np.testing.assert_allclose(a, [-1.6, 0.4])
        with self.assertRaises(ValueError):
            g.bounds([1, 2], [4, 4], [4, 3], [1, -1], 5)

    def test_completion(self):
        flow, v, status, _ix, _t, _order = g.frozen()
        self.assertEqual(flow[flow.trial.eq(g.DAPA)].randomized.sum(), 48)
        self.assertEqual(flow[flow.trial.eq(g.DAPA)].registry_started.sum(), 46)
        self.assertEqual(flow[flow.trial.eq(g.EMPA)].completed.sum(), 42)
        self.assertEqual(v[v.measure.eq(g.ADAS)].n.sum(), 40)
        self.assertEqual(v[v.measure.eq("serious treatment-related")].n.sum(), 46)
        self.assertEqual(status.status.eq("not posted").sum(), 7)

    def test_multiplicity(self):
        _flow, _v, _status, ix, t, _order = g.frozen()
        self.assertEqual(t.family.value_counts().to_dict(), {"other": 4, "main": 2})
        np.testing.assert_allclose(t[t.measure.str.contains("Stroop")].holm, [0.184])
        self.assertTrue(t.holm.ge(t.p).all())
        self.assertFalse(t.clear_positive.any())
        self.assertTrue((ix[ix.measure.eq(g.ADAS)].worst_90 < 0).all())

    def test_exposure(self):
        v = g.exposure().set_index("drug")
        self.assertEqual(v.loc[g.D, "particle"], 3)
        self.assertEqual(v.loc[g.E, "particle"], 9)
        self.assertTrue(v.multiple.between(27, 29).all())
        self.assertAlmostEqual(v.loc[g.E, "free_peak_nm"], 36.26)


if __name__ == "__main__":
    unittest.main()
