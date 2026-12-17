"""Test replicate direction, denominators, missing follow-up and rank order."""

import unittest

import numpy as np
import pandas as pd

import first as f


class RepeatTests(unittest.TestCase):
    def test_boundary(self):
        a = np.array([-2, -3, -2.5])
        b = np.full(3, -4)
        c = np.full(3, -1.0)
        d = np.array([0, -1, -1.1])
        self.assertEqual(f.joint(a, b, c, d).tolist(), [False, True, False])
        c[0] = np.nan
        with self.assertRaises(ValueError):
            f.joint(a, b, c, d)

    def test_pairs(self):
        a, b, later = f.pair()
        self.assertEqual(len(a), 1516)
        self.assertTrue(a.index.equals(b.index))
        self.assertEqual(len(later), 80)
        self.assertEqual(later.sum(), 25)
        self.assertEqual((a.second_positive & b.second_positive).sum(), 13)

    def test_order(self):
        k = list("abcdef")
        df = pd.DataFrame(
            {"key": k, "rule": f.PRIME, "score": np.arange(6), "rank": range(6, 0, -1)}
        )
        x = pd.DataFrame({v: np.arange(6) for v in f.RULES.values()}, index=k)
        flags = pd.Series([True, True, False, False, False, False], index=k)
        ranks = f.ranking(df, x, flags)
        self.assertEqual(ranks[f.PRIME].idxmax(), "f")
        self.assertEqual(ranks["First pass then " + f.PRIME].idxmax(), "b")
        self.assertEqual(ranks.loc["c", f.BASE], 2)
        with self.assertRaises(ValueError):
            f.ranking(df.head(5), x, flags)
        with self.assertRaises(ValueError):
            f.ranking(df.assign(rank=1), x, flags)

    def test_unknown(self):
        x = pd.DataFrame(
            {
                "first": [1, 1, 1, 0, 0, 0],
                "second": [1, 1, 0, 1, 0, 1],
                "family": list("abcdef"),
                "flag": [0, 0, 0, 0, 0, 0],
                "later": [1, np.nan, 1, 0, np.nan, 0],
            }
        )
        x[["first", "second"]] = x[["first", "second"]].astype(bool)
        x["both"] = x["first"] & x.second
        r = f.metrics(x)
        self.assertEqual(
            [r[k] for k in ("hits", "second", "later", "later_unknown", "later_miss")],
            [2, 3, 2, 2, 1],
        )
        self.assertNotIn("later_subset5", r)
        stats = f.repeat_cost(x)
        self.assertEqual(stats["second_lost"], 2)
        self.assertEqual(stats["assays"], 9)

    def test_replay(self):
        f.run(check=True)
        x = f.read(f.HERE / "first.csv")
        self.assertTrue((x.later + x.later_miss + x.later_unknown).eq(5).all())
        self.assertTrue((x.later10 + x.later_miss10 + x.later_unknown10).eq(10).all())
        self.assertTrue(x.hits.le(x.second).all())
        main = x[x.pool.eq("near")]
        self.assertEqual(main.n.unique().tolist(), [1086])
        a = f.read(f.HERE / "results.csv")
        controls = a.query("pool=='near' and fraction==1").set_index("rule")
        for d in (f.FORWARD, f.REVERSE):
            compared = main[main.direction == d].set_index("rule").loc[controls.index]
            np.testing.assert_array_equal(controls.hits, compared.hits)
            np.testing.assert_array_equal(controls.hits10, compared.hits10)
            np.testing.assert_array_equal(controls["flags"], compared["flags"])


if __name__ == "__main__":
    unittest.main()
