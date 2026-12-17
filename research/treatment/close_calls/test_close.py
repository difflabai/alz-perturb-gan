"""Audit pair sharing, weighting, selection and input boundaries."""

import unittest

import numpy as np

from display import verify as chart
from score import Cases, draws, verify
from selective import COLUMNS, FEATURES, MEASURED, PG, STUDY, SWAP, keep, local, weights


class Checks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        t, cls.p = verify()
        cls.t = t.join(local("outcomes.csv.gz"))

    def testNoExternalInputs(self):
        self.assertFalse(any("THP" in c for c in COLUMNS))
        self.assertEqual(len(FEATURES), 16)
        self.assertEqual(
            list(np.array(FEATURES)[list(SWAP)]),
            [
                "Raw pattern",
                "Solvent pattern",
                "CellGemma generated",
                "Linked generated",
                "Full generated",
            ],
        )
        x = local("rules.csv").set_index("method")
        self.assertTrue((x.loc["Measured ridge"].to_numpy()[list(SWAP)] == 0).all())
        self.assertEqual(set(MEASURED), set(range(16)) - set(SWAP))
        self.assertEqual(len(PG), 2)

    def testLockedRows(self):
        a = self.t
        self.assertTrue(a.left_family.ne(a.right_family).all())
        self.assertTrue(a.a.ne(a.b).all())
        self.assertTrue(a.loc[a.external].dose.eq(10).all())
        self.assertEqual(
            a.external.sum(), {"copd": 32861, "osteo": 4750, "alz": 4254}[STUDY]
        )
        self.assertTrue(a.external.eq(a.transfer.ne("")).all())
        for s in a[a.repeat].itertuples():
            self.assertEqual(len({s.a, s.b, s.t1, s.t2}), 4)
        t = a[a.group.eq("Listed")]
        self.assertTrue(t.t1.eq(t.t2).all())

    def testBalanceAndTies(self):
        t = self.t[self.t.repeat].copy()
        t["original"] = t.original.astype(float)
        c = Cases(t, self.p, "original")
        idx = c.rows("Raw", 25)
        self.assertEqual(len(idx), (len(t) + 3) // 4)
        self.assertTrue(
            np.array_equal(idx, keep(self.p.loc[t.index, "Raw"].to_numpy(), 25))
        )
        w = weights(t.iloc[idx])
        np.testing.assert_allclose(c.balance(idx), w / w.sum(), atol=1e-13)
        np.testing.assert_array_equal(
            keep(np.array([1.0, -1.0, 1.0, -0.5, 0.2]), 25), [0, 1]
        )
        self.assertAlmostEqual(c.assess("Coin flip", 100)[2]["accuracy"], 0.5)

    def testBootstrapCluster(self):
        a = np.array([[0, 1, 2], [1, 0, 2]])
        result = draws(a, np.eye(3), draws=5)
        w = np.random.default_rng(1712).exponential(size=(5, 3))
        np.testing.assert_allclose(
            result, np.c_[w[:, 0] * w[:, 1], w[:, 0] * w[:, 1], w[:, 2]]
        )

    def testCountAndWeights(self):
        q = local("performance.csv.gz")
        self.assertTrue(q.accuracy.between(0, 1).all())
        self.assertTrue(((q.eligible * q.percent + 99) // 100 == q.retained).all())
        self.assertTrue(
            q[q.method == "Coin flip"].accuracy.sub(0.5).abs().lt(1e-11).all()
        )
        a = local("growth.csv")
        self.assertTrue(
            (a.low_growth + a.unknown_growth + a.adequate_growth).eq(a.selected).all()
        )
        q = local("examples.csv")
        self.assertEqual(len(q), {"copd": 3320, "osteo": 1188, "alz": 856}[STUDY])
        self.assertFalse((q.fit & q.clear).any())
        chart()


if __name__ == "__main__":
    unittest.main()
