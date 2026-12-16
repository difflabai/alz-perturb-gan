"""Synthetic regressions. No public individual records or network needed."""

import unittest

import numpy as np
import pandas as pd

from exams import attach, balance, design, holm, linearize, score_fit
from select_users import GROUPS, grouped, safe, transport_zeros


class Tests(unittest.TestCase):
    def test_three_endpoints(self):
        data = pd.DataFrame(
            {
                "cycle": ["X"] * 3,
                "SEQN": [1, 2, 3],
                "OSQ060": [1, 2, 1],
                "PFQ057": [1, 2, 1],
            }
        )
        x = data[["cycle", "SEQN"]].assign(
            SPXNSTAT=1,
            SPXNFEV1=1500,
            SPXNFVC=3000,
            SPXNQFVC=["A", "C", "A"],
            SPXNQFV1="B",
            SPXBSTAT=[1, 1, 2],
            SPXBFEV1=1600,
            SPXBFVC=3100,
            SPXBQFVC="B",
            SPXBQFV1="B",
            DXAFMRST=[1, 1, 2],
            DXXFMBCC=[0, 4, 0],
            DXXOFBMD=0.8,
            DXXNKBMD=0.7,
            CFDCCS=[1, 2, 1],
            CFDCSR=[0, 3, 11],
            CFDCST1=4,
            CFDCST2=5,
            CFDCST3=6,
        )
        for name, target, other, completed in [
            ("copd", 1500, 50, 2),
            ("osteo", 0.8, 0.7, 1),
            ("alz", 0, 5, 1),
        ]:
            u = attach(data, x, name)
            self.assertEqual(u.complete.sum(), completed)
            self.assertEqual(u.y[0], target)
            self.assertEqual(u.other[0], other)
            self.assertTrue(u.loc[~u.complete, "y"].isna().all())
        self.assertFalse(attach(data, x, "copd").closer[2])

    def test_xport_and_prescriptions(self):
        z = transport_zeros(pd.DataFrame({"x": [2.0**-260, 0, 2026, np.nan]}))
        self.assertEqual(z.x.tolist()[:3], [0, 0, 2026])
        self.assertTrue(np.isnan(z.x.iloc[-1]))
        people = pd.DataFrame({"cycle": "X", "SEQN": range(7)})
        rx = pd.DataFrame(
            {
                "cycle": "X",
                "SEQN": [0, 1, 1, 2, 3, 4, 4, 5, 5, 6],
                "RXDDAYS": [180, 230, 7, 365, 179, 210, 240, 243, 155, 99999],
                "drug": [
                    "pantoprazole",
                    "omeprazole",
                    "esomeprazole",
                    "omeprazole; sodium bicarbonate",
                    "omeprazole",
                    "omeprazole",
                    "omeprazole",
                    "omeprazole",
                    "ranitidine",
                    "pantoprazole",
                ],
            }
        )
        _r, u = next(grouped(people, rx, GROUPS[GROUPS.group == "ppi"]))
        self.assertEqual(u.SEQN.tolist(), [0, 5])
        self.assertEqual([safe(0), safe(9), safe(10)], ["<10", "<10", "10"])

    def test_score_contribution(self):
        rng = np.random.default_rng(15)
        x = np.column_stack([np.ones(75), rng.normal(size=(75, 4))])
        a = (rng.normal(size=75) + x[:, 1] * 0.7 > 0).astype(int)
        y = rng.normal(size=75) + x[:, 2] + 0.5 * a
        w = np.exp(rng.normal(size=75) * 0.45)
        fit = score_fit(x, a, w)
        mt, mr, v = linearize(x, a, y, fit)
        self.assertAlmostEqual(sum(v), 0, places=6)
        for i in [0, 4, 61, 74]:
            delta = 1e-5
            ww = w.copy()
            ww[i] *= 1 + delta
            t, r, _ = linearize(x, a, y, score_fit(x, a, ww))
            self.assertAlmostEqual(v[i], (t - r - mt + mr) / delta, places=5)
        m, r, z = linearize(x, 1 - a, y, score_fit(x, 1 - a, w * 10))
        self.assertAlmostEqual(m, mr)
        self.assertAlmostEqual(r, mt)
        np.testing.assert_allclose(z, -v, atol=1e-7)
        ow = fit[0] * np.where(a, 1 - fit[1], fit[1])
        b = balance(pd.DataFrame(x[:, 1:]), a, w, ow)
        self.assertLess(b.after.max(), b.before.max())

    def test_clusters_and_multiplicity(self):
        z = pd.DataFrame(
            {
                "cycle": "X",
                "SDMVSTRA": [1, 1, 2, 2, 3, 3],
                "SDMVPSU": [1, 2, 1, 2, 1, 2],
            }
        )
        df, se = design(z.iloc[:3], z, [1, 2, -3])
        self.assertEqual(df, 1)
        self.assertAlmostEqual(se, np.sqrt(10))
        np.testing.assert_allclose(holm([1, 0.03, 0.01, 0.1]), [1, 0.09, 0.04, 0.20])


if __name__ == "__main__":
    unittest.main()
