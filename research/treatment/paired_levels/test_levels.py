"""Unit and replay checks for the expanded two-level comparisons."""

import unittest

import numpy as np
import pandas as pd

import choose as ch
import judge
import learn
import make as m

if ch.HERE == ch.PREVIOUS:
    raise ValueError("Overlapping inputs")
import fit


def get(k):
    return ch.frame(ch.HERE / k)


class PairTests(unittest.TestCase):
    def test_all_rows(self):
        x = get("all_drugs.csv")
        k = ch.frame("parent_levels/current.csv")
        self.assertTrue(x.key.is_unique)
        self.assertEqual(set(x.key), set(k.key))
        self.assertTrue(x.loc[x.high.notna(), "gap"].eq("covered").all())
        self.assertTrue(x.loc[x.high.isna(), "pass_direct"].isna().all())
        lost = x[x.lab == "Too little data"]
        self.assertFalse(lost.high.notna().any())
        a = x[x.high.notna()]
        self.assertTrue((a.low * 2 <= a.high).all())
        self.assertTrue((a.high <= a.free_peak).all())
        self.assertTrue((a.high <= ch.fixed.LIMIT).all())
        self.assertTrue((a.lines >= 3).all())
        self.assertTrue((a.high <= a.uncapped_high).all())
        self.assertEqual(
            len(a),
            sum(
                a[c].sum()
                for c in (
                    "added_without_predictor",
                    "recovered_by_cap",
                    "previously_in_range",
                )
            ),
        )

    def test_measurements(self):
        a = get("cap_lines.csv.gz")
        a = a[a.scope == "all"]
        self.assertFalse(a.line.eq(ch.fixed.LINE).any())
        self.assertGreaterEqual(a.plates.min(), 2)
        x = a[a.key.eq(a.key.iloc[0])].copy()
        t = m.measures(x)
        self.assertEqual(len(t), 1)
        for cols, field in [
            (["first_direct", "later_direct"], "Mean"),
            (["first_separate", "later_separate"], "Generated mean"),
        ]:
            expected = x.groupby("line")[cols].min().min(axis=1).mean()
            self.assertAlmostEqual(t[field].iloc[0], expected)
        for bad in [
            x.iloc[1:],
            pd.concat([x, x.head(1)]),
            x.assign(line=ch.fixed.LINE),
            x.assign(plates=1),
        ]:
            with self.assertRaises(ValueError):
                m.measures(bad)

    def test_training(self):
        v = learn.inputs()
        train = v.fold.ge(0).to_numpy()
        self.assertTrue(v.label.isna().equals(v.fold.lt(0)))
        self.assertFalse(set(v[train].family) & set(v[~train].family))
        X = v[m.VARS].to_numpy()
        a = fit.normalize(X, train)
        X[~train] = 1e9
        b = fit.normalize(X, train)
        for i in [1, 2]:
            np.testing.assert_array_equal(a[i], b[i])
        np.testing.assert_array_equal(a[0][train], b[0][train])
        weights = get("weights.csv").set_index("method")
        for r in [22, 251]:
            p = weights.loc[f"ParticleGAN {r}"]
            d = weights.loc[f"Direct swap {r}"]
            np.testing.assert_allclose(
                p[m.VIEWS].to_numpy() + p[m.GEN].to_numpy(), d[m.VIEWS]
            )
            self.assertTrue((d[m.GEN] == 0).all())
            np.testing.assert_array_equal(p[m.LEVELS], d[m.LEVELS])

    def test_no_doubled_growth(self):
        z = get("outcomes.csv")
        self.assertFalse((z.same_reading & z.growth.eq("clear")).any())
        self.assertFalse(
            (
                z.both
                & (~z.within | ~z.pass_generated | ~z.pass_direct | z.same_reading)
            ).any()
        )
        a = z[z.panel == ch.PRIMARY]
        self.assertTrue(a.within.all())
        if ch.STUDY == "osteo":
            self.assertEqual(a.loc[a.pass_direct, "name"].tolist(), ["pralatrexate"])
            self.assertTrue(a[a.pass_direct].nearby_warning.all())
        else:
            self.assertEqual(a.pass_direct.sum(), 0)

    def test_score(self):
        judge.run(True)
        q = get("results.csv")
        s = q[(q.panel == ch.PRIMARY) & (q.subset == "all")]
        self.assertEqual(s.n.nunique(), 1)
        self.assertEqual(s.rule.nunique(), 44)
        self.assertTrue((q.repeat5 <= q.repeat10).all())
        self.assertTrue((q.repeat10 <= q.available).all())
        self.assertTrue((q.available <= q.n).all())
        self.assertFalse(judge.decide(q, get("intervals.csv"))["advance"])

    def test_replay(self):
        m.make(True)
        learn.learn(check=True, replay=True)


if __name__ == "__main__":
    unittest.main()
