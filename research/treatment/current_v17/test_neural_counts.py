"""Regression checks for the two independent readouts in the neural screen."""

import unittest

import numpy as np
import pandas as pd

import neural_rank as n
import neural_score as m
import treated_levels as y


class RepeatTest(unittest.TestCase):
    def test_disjoint_vehicle_null(self):
        # Insufficient vehicle wells should never generate extra comparisons.
        rng = np.random.default_rng(23)
        mat = rng.normal(size=(10, 40))
        a = rng.normal(size=(40, 3))
        state = y.make(mat, a)
        self.assertIsNone(y.vehicle_null(state, 4, 4))
        result = y.vehicle_null(state, 3, 3, 8)
        for name in ["low", "high", "both", "same_sign", "every"]:
            np.testing.assert_array_equal(
                result[name], y.vehicle_null(state, 3, 3, 8)[name]
            )
        order = np.argsort(np.random.default_rng(y.p.SEED).random((8, 10)), axis=1)
        ref = mat[order[0, 6:]].mean(0)
        for name, j in [("low", 0), ("high", 3)]:
            val = mat[order[0, j : j + 3]] - ref
            np.testing.assert_allclose(y.p.opposite(val.mean(0), a), result[name][0])
            np.testing.assert_allclose(
                y.p.opposite(val, a).min(0), result["well_" + name][0]
            )

    def test_mean_is_not_unanimous(self):
        a = np.arange(8, dtype=float)
        rows = np.outer(np.array([-3.0, -3.0, 1.0, -1.0, -1.0, -1.0, 0.0, 0.0, 0.0]), a)
        est = y.make(rows, a[:, None])
        x, z, r = np.split(np.eye(9)[None, ...], 3, axis=1)
        result = y.paired(est, x, z, r, r)
        self.assertTrue(result["both"].item())
        self.assertFalse(result["every"].item())

    def test_do_not_turn_replicates_into_drugs(self):
        c = n.raw_counts()
        self.assertEqual(c.id.nunique(), 80)
        self.assertEqual(len(c), 85)
        self.assertGreaterEqual(c.n_1.min(), 3)
        self.assertGreaterEqual(c.n_10.min(), 2)
        self.assertTrue((c.n_10 > c.retained_10).any())
        a, b = (
            n.pick(c.sample(frac=1, random_state=13), which).set_index("id")
            for which in n.SELECTIONS
        )
        self.assertEqual((a.plate != b.plate).sum(), 5)
        self.assertEqual(a.key.ne("").sum(), 77)
        self.assertTrue(a.key.equals(b.key))
        with self.assertRaises(ValueError):
            n.after(c.assign(ratio_1=0))

    def test_hold_out_query_and_all_its_relatives_on_other_plates(self):
        rng = np.random.default_rng(234)
        x = rng.normal(size=(13, 20))
        cov = n.kernels.cosine(x)
        fam = np.array(list("abcdefabcdefg"))
        pl = np.array([1] * 6 + [2] * 7)
        target = np.arange(13) % 2
        for f in n.FRACTIONS:
            folds = list(n.partitions(fam, f))
            self.assertEqual(len(folds), 7)
            np.testing.assert_array_equal(
                np.sort(np.concatenate([b for _, b in folds])), np.arange(13)
            )
            for train, test in folds:
                self.assertFalse(set(fam[train]) & set(fam[test]))

            def call(labels, f=f):
                return n.predict(cov, {"Trial": np.eye(len(x))}, fam, pl, labels, f)

            base, info = call(target)
            other, info2 = call(np.where(fam == "a", 1 - target, target))
            pd.testing.assert_frame_equal(base[fam == "a"], other[fam == "a"])
            pd.testing.assert_frame_equal(info[fam == "a"], info2[fam == "a"])
            pred, z = call(np.ones(13))
            np.testing.assert_array_equal(pred.to_numpy(), 1)
            self.assertTrue(z.constant.all())

    def test_weighted_precision_is_explicit_resampling(self):
        lab = np.array([1, 0, 1, 1])
        wt = np.array([2, 3, 0, 2])
        self.assertAlmostEqual(m.precision(lab), (1 + 2 / 3 + 3 / 4) / 3)
        # In the family bootstrap an item selected twice has tied rank.
        self.assertAlmostEqual(m.precision(lab, wt), (2 + 2 * 4 / 7) / 4)
        self.assertEqual(m.precision(1 - lab, wt), 3 / 5)

    def test_fixed_forecasts_and_call_counts(self):
        preds = n.frozen()
        self.assertEqual(len(preds), 8778)
        self.assertNotIn("warning", preds)
        labels = n.read(n.NQ / "microscopy.csv")
        counts = n.raw_counts().merge(
            labels, on=["plate", "name", "id"], validate="1:1"
        )
        data = pd.concat([m.align(x, counts) for _, x in preds.groupby("policy")])
        stats, curves = m.summarize(data)
        self.assertFalse(m.judge(stats, n.read(n.NQ / "intervals.csv")).passes.all())
        for policy in n.SELECTIONS:
            q = curves[policy, 1, n.MAIN]
            self.assertEqual(q.id.nunique(), 77)
            self.assertEqual(q.family.nunique(), 68)
        for t in m.counts(counts).itertuples():
            self.assertEqual(t.flagged, t.false_alarms + t.true_alarms)
            self.assertEqual(t.warnings, t.true_alarms + t.missed)
        s = m.signals(counts)
        self.assertEqual(len(s), 63)
        self.assertEqual(s.every.sum(), 6)
        self.assertEqual(s.loc[s.every, "warning"].sum(), 0)


if __name__ == "__main__":
    unittest.main()
