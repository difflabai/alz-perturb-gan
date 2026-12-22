"""Check drug weighting, omitted families and trial identity after refitting."""

import unittest

import numpy as np

from iteration_scope import local_imports, require_local

with local_imports():
    import target_robustness as t
require_local(t)


class Refits(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.z = t.a.read(t.P / "comparisons.csv")
        cls.v = t.a.read(t.P / "individual.csv")
        cls.view = cls.z[cls.z.covered & ~cls.z.external].copy()
        cls.s = t.scores(cls.z, cls.v)

    def test_denominators(self):
        t.run(True)
        self.assertEqual(len(self.s), 2 * 3 * len(t.CONTROLS))
        self.assertFalse(self.s.duplicated(["panel", "model", "control"]).any())
        for r in self.s.itertuples():
            z = self.view if r.panel == "target" else self.view[~self.view.structure]
            self.assertEqual(z.key.nunique(), r.drugs)
            self.assertEqual(z.family.nunique(), r.families)
            m = z.target
            if r.model != "average":
                d = self.v[
                    (self.v.step == t.q.p.FINAL)
                    & (self.v.arm == "target")
                    & (self.v.seed == int(r.model))
                ]
                m = z.trial.map(d.set_index("trial").value)
            g = (
                z.assign(change=abs(m - z.y) - abs(z[r.control] - z.y))
                .groupby(["family", "key"])
                .change.mean()
                .reset_index()
            )
            self.assertAlmostEqual(g.change.mean(), r.change)
            self.assertAlmostEqual(r.error - r.reference, r.change)
            self.assertEqual((g.change < 0).sum(), r.closer)
            diffs = [g.loc[g.family.ne(f), "change"].mean() for f in set(g.family)]
            self.assertAlmostEqual(max(diffs), r.maximum)
            self.assertAlmostEqual(min(diffs), r.minimum)
            self.assertAlmostEqual(
                g.loc[g.family.ne(r.largest_omission), "change"].mean(), r.maximum
            )
            self.assertTrue(np.isfinite([r.lower, r.upper]).all())

    def test_no_missing_seed(self):
        row = self.view.trial.iloc[0]
        i = (
            (self.v.trial == row)
            & (self.v.seed == t.q.p.SEEDS[0])
            & (self.v.step == t.q.p.FINAL)
            & (self.v.arm == "target")
        )
        with self.assertRaises(ValueError):
            t.scores(self.z, self.v[~i])
        with self.assertRaises(AssertionError):
            t.scores(self.z, self.v.assign(value=self.v.value + i * 1.0))


if __name__ == "__main__":
    unittest.main()
