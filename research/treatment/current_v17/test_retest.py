import json
import unittest

import numpy as np
import pandas as pd

import family_metrics as fm
import retest_control as fixture
import retest_counts as counts
import retest_eval as e
import retest_fit as f
from retest_fit import P, p, r, read


class Checks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.t, cls.z, cls.top = f.frozen()
        cls.x = read(P / "observed.csv.gz")

    def test_no_repeat_identity_or_series(self):
        t = self.t
        self.assertTrue(t.inchikey.is_unique)
        self.assertEqual(len(t), t.key.nunique())
        plates = read(P / "plates.csv.gz")
        self.assertFalse(plates.duplicated(r.PLATE).any())
        np.testing.assert_array_equal(t.n, plates.groupby("key").size().loc[t.key])
        self.assertTrue(t.n.ge(2).all())
        for k in range(4):
            seen = set()
            for frac in f.FRACTIONS:
                fit, held = r.split(t, k, frac)
                self.assertTrue(seen <= set(t.family[fit]))
                seen = set(t.family[fit])
                self.assertTrue(seen.isdisjoint(t.family[held]))
                self.assertTrue(
                    set(plates[plates.key.isin(t.key[fit])].rna_plate).isdisjoint(
                        plates[plates.key.isin(t.key[held])].rna_plate
                    )
                )
                for h in set(t.fold[fit]):
                    a, b = r.inner(t, fit, h)
                    self.assertFalse((a & b).any())
                    self.assertTrue(set(t.series[a]).isdisjoint(t.series[b]))
                    self.assertTrue(set(t.family[a]).isdisjoint(t.family[b]))
                    self.assertFalse(((a | b) & held).any())

    def test_held_values_cannot_train(self):
        n = 40
        rng = np.random.default_rng(88)
        t = pd.DataFrame(
            {
                "key": list(range(n)),
                "fold": np.arange(n) % 4,
                "series": np.arange(n) % 8,
                "family": [str(i) for i in range(n)],
                r.DOSE: np.linspace(0.01, 5, n),
            }
        )
        t.loc[1, "family"] = t.at[0, "family"]
        first = pd.DataFrame(
            rng.normal(size=(n, 4)),
            columns=["direct", "projected", "generated", "adjusted"],
        )
        first["key"] = t.key
        first.loc[3, "adjusted"] = np.nan
        raw = rng.normal(size=(n, 12))
        panel = p.predictors(t, first, raw, np.eye(n), 0)
        response = rng.normal(size=n)
        train, _test, x, z = panel.features(response, 0, 1)
        self.assertFalse(train[1])
        response[~train] = np.nan
        v = panel.features(response, 0, 1)
        np.testing.assert_array_equal(x, v[2])
        np.testing.assert_array_equal(z, v[3])
        self.assertTrue(np.isfinite(x).all())

    def test_tied_knn_and_resampling(self):
        self.assertAlmostEqual(
            p.close(np.array([[0.5, 0.1, 0.1, 0.1, 0.1]]), np.arange(1, 6.0))[0],
            (1 + 3.5 * 2) / 3,
        )
        t = pd.DataFrame(
            {
                "key": list("abcdefghijkl"),
                "fold": np.repeat([0, 1], 6),
                "family": list("AABCDEFGAABJ"),
            }
        )
        x = np.column_stack([np.arange(12), np.repeat(0.0, 12), np.arange(12) % 4])
        y = np.arange(12) % 2 == 0
        labels = list("ABC")
        _, u, ix, stats = fm.fixed(t, x, np.arange(12), y, labels, 3)
        self.assertEqual(u.loc[1, "correct"], 0.5)
        np.testing.assert_array_equal(ix[:, 1], [0, 1, 2, 6, 7, 8])
        ranks, i, j, w = stats
        ct, ids = fm.resamples(t, "family", False, 40, 12)
        count, ok = fm.weighted_hits(ct, ids, y, ranks, 3)
        order = fm.weighted_order(ct, ids, i, j, w)
        for n, weights in enumerate(ct[:, ids]):
            a = np.repeat(np.arange(len(t)), weights)
            row = t.iloc[a].reset_index(drop=True)
            ii, jj = fm.indices(row, y[a])
            if len(ii):
                exp = (1 + np.sign(x[a[ii]] - x[a[jj]])).mean(0) / 2
                np.testing.assert_allclose(order[n], exp)
            else:
                self.assertTrue(np.isnan(order[n]).all())
            if ok[n]:
                expected = np.zeros(len(labels))
                for k in [0, 1]:
                    eligible = a[t.fold.to_numpy()[a] == k]
                    for col in range(len(labels)):
                        expected[col] += y[
                            eligible[np.argsort(-x[eligible, col], kind="stable")[:3]]
                        ].sum()
                np.testing.assert_array_equal(count[n], expected)
        with self.assertRaises(ValueError):
            fm.resamples(t, "family", True, 2, 25)

    def test_objective_and_decisions(self):
        y = self.x.hit.to_numpy()
        scores = self.z[self.z.fraction.eq(1)][[f.PG, f.BASE, "Direct"]].to_numpy()
        i, _j = f.pair_indices(self.t, y)
        np.testing.assert_array_equal(np.sort(i), np.sort(fm.indices(self.t, y)[0]))
        held = read(P / "summary.csv")
        z = held[held.fraction.eq(1)].set_index("rule").loc[[f.PG, f.BASE, "Direct"]]
        np.testing.assert_allclose(
            f.Objective(self.t, y, "Ordering")(scores), z.correct
        )
        np.testing.assert_array_equal(
            np.floor(f.Objective(self.t, y, f.PRIMARY)(scores)), z.hits
        )
        self.assertEqual(
            e.decision(held), json.loads((P / "decision.json").read_text())
        )
        fixture.run(False, True)

    def test_held_budget_and_exposures(self):
        summary = read(P / "summary.csv")
        data = read(P / "selected.csv.gz")
        for field in ["hit", "twice", "all_plates", "follow", "plausible"]:
            scores = data.groupby(["rule", "fraction"])[field].sum().sort_index()
            expected = summary.set_index(["rule", "fraction"])[
                "hits" if field == "hit" else field
            ].sort_index()
            np.testing.assert_array_equal(scores, expected)
        self.assertTrue(data.groupby(["rule", "fraction", "fold"]).size().eq(f.K).all())
        acts = read(f.ROUND / "outcomes.csv").set_index("id").outcome.eq("pass")
        for k, items in json.loads((f.ROUND / "picks.json").read_text()).items():
            self.assertEqual(
                acts.loc[items].sum(),
                summary.loc[summary.rule.eq(k) & summary.fraction.eq(1), "hits"].item(),
            )
        self.assertTrue((self.x["hit"] == (self.x.later > f.cutoff())).all())
        self.assertTrue((self.x.loc[self.x.follow, "growth"] == "clear").all())

    def test_image_audit(self):
        counts.save(
            "count_check.csv.gz",
            counts.coverage(self.x, read(P / "count_levels.csv.gz")),
            True,
        )
        t = pd.DataFrame({"key": ["one", "two", "three"], r.DOSE: [1.0, 0.01, 5.0]})
        a = pd.DataFrame(
            {
                "key": ["one", "one", "two", "three"],
                "n": [2, 3, 2, 1],
                "level": [2.0, 0.5, 0.021, 5.0],
            }
        )
        v = counts.closest(t, a)
        self.assertEqual(list(v.key), ["one"])
        self.assertEqual(v.level.item(), 0.5)
        self.assertFalse(v.within_one_percent.item())
        with self.assertRaises(ValueError):
            counts.closest(t, pd.concat([a, a]))


if __name__ == "__main__":
    unittest.main()
