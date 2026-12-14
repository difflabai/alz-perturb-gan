import unittest

import numpy as np
import pandas as pd

from ranking import auc, combined, evaluate, panel


class RankTests(unittest.TestCase):
    def setUp(self):
        self.arms = panel()
        self.x = self.arms.role.eq("reference").astype(float).to_frame("a")

    def test_separation(self):
        r, _, o = evaluate(self.x, self.arms)
        self.assertEqual(r["auc"], 1)
        self.assertEqual(r["uniform_tail"], 1 / 70)
        self.assertEqual(r["swap_tail"], 1 / 16)
        self.assertEqual(r["win_every_profile"], 4)
        self.assertTrue(o.auc.eq(1).all())

    def test_equal(self):
        d = self.x.assign(b=-self.x.a)
        r, _, o = evaluate(d.sample(frac=1, random_state=2), self.arms)
        self.assertEqual(r["auc"], 0.5)
        self.assertEqual(r["uniform_tail"], 1.0)
        self.assertEqual(r["ties"], 4)
        self.assertEqual(r["min_profile_auc"], 0.0)
        self.assertTrue(o.auc.eq(0.5).all())

    def test_auc_mixture(self):
        self.assertAlmostEqual(
            auc([0.0, 1.0, 1.0, 2.0], np.array([False, True, False, True])), 0.875
        )

    def test_mixed(self):
        t = []
        for name, n in [("neuron", 3), ("osteoclast", 2), ("basal", 4)]:
            for ix in range(n):
                for k, z in self.x.a.items():
                    t.append([name, ix, "average", k, z, -z, z * 2])
        df = pd.DataFrame(
            t,
            columns=[
                "project",
                "profile",
                "seed",
                "name",
                "v17",
                "direct",
                "empirical",
            ],
        )
        a, b, c = combined(df, self.x)
        self.assertEqual((len(a), len(b), len(c)), (12, 96, 96))
        self.assertTrue(a.loc[a.rule.eq("v17"), "wins"].eq(4).all())
        self.assertTrue(a.loc[a.rule.eq("direct"), "wins"].eq(0).all())


if __name__ == "__main__":
    unittest.main()
