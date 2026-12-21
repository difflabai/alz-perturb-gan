"""Independent checks of the archived arithmetic and the held-drug analysis."""

import unittest

import numpy as np
import pandas as pd

from iteration_scope import local_imports, require_local

with local_imports():
    import responder_check as check
    import responder_data as data
    import responder_eval as ev
    import responder_fit as fit
    import responder_models as models
    from outside_search import STUDY
    from responder_screen import OUT, SCREEN, rows
require_local(data, check, ev, fit, models)
SEEN, N, G = {"copd": (43, 19, 11), "alz": (132, 7, 7), "osteo": (18, 9, 5)}[STUDY]


class Data(unittest.TestCase):
    def test_decisions(self):
        chosen = data.locked()
        ids = {r["trial"] for r in rows(SCREEN)}
        self.assertEqual(len(ids), SEEN)
        self.assertEqual(ids, {r["trial"] for r in rows(OUT / "records.csv")})
        self.assertEqual(len(chosen), 7 if STUDY == "osteo" else N)
        self.assertEqual(len({v["key"] for v in chosen}), 3 if STUDY == "osteo" else G)
        for r in chosen:
            self.assertAlmostEqual(
                float(r["x"]), float(r["left_mean"]) - float(r["right_mean"])
            )
            self.assertAlmostEqual(
                float(r["y"]), float(r["left_pct"]) - float(r["right_pct"])
            )
        for name in ("left", "right"):
            self.assertTrue(all(0 <= float(r[name + "_pct"]) <= 100 for r in chosen))

    def test_overlap(self):
        x = [{"ingredients": k} for k in ("a|b", "c", "e", "d|c", "b|d")]
        self.assertEqual(
            data.labels(x), ["a|b|c|d", "a|b|c|d", "e", "a|b|c|d", "a|b|c|d"]
        )
        # The label of a drug combination must include the full transitive closure.
        r = data.locked()
        for seed in range(30):
            np.random.default_rng(seed).shuffle(r)
            self.assertEqual(data.labels(r), [v["key"] for v in r])
        for k in {v["key"] for v in r}:
            members = set(
                "|".join(v["ingredients"] for v in r if v["key"] == k).split("|")
            )
            self.assertEqual(members, set(k.split("|")))
            self.assertTrue(
                all(
                    not (members & set(v["ingredients"].split("|"))) or v["key"] == k
                    for v in r
                )
            )
        t = fit.panel()
        self.assertEqual((t.trial.nunique(), t.key.nunique()), (N, G))
        for k in t.key.unique():
            u, q = fit.folds(t, k)
            self.assertEqual(set(q), {"trial", "key", "drug", "x"})
            self.assertEqual(len(u) + len(q), N)
            self.assertFalse(set(q.trial) & set(u.trial))
            self.assertFalse(
                set("|".join(u.ingredients).split("|")) & set(k.split("|"))
            )
            ix = t.index[t.key != k][0]
            leaked = t.copy()
            leaked.at[ix, "ingredients"] = k
            with self.assertRaises(ValueError):
                fit.folds(leaked, k)

    def test_means(self):
        for x, s, v in [
            (-100, "copd", (0, 0)),
            (4, "copd", (0, 100)),
            (100, "copd", (100, 100)),
            (0, "alz", (0, 75)),
            (3, "alz", (100, 100)),
            (-3, "alz", (0, 0)),
            (-50, "osteo", (0, 50)),
            (1, "osteo", (0, 100)),
        ]:
            np.testing.assert_allclose(models.limits(x, s), v)
        self.assertAlmostEqual(models.entropy(0), 300 / 7)
        for x in np.linspace(-3, 3, 25):
            lo, hi = models.limits(x, "alz")
            self.assertTrue(lo - 1e-9 <= models.entropy(x) <= hi + 1e-9)
        with self.assertRaises(ValueError):
            models.limits(3.1, "alz")
        with self.assertRaises(ValueError):
            models.limits(-101, "osteo")

    def test_normal_fit_cannot_see_held_shares(self):
        t = fit.panel()
        original = models.other_models(t)
        for k, a in zip(sorted(t.key.unique()), original, strict=True):
            u = t.copy()
            u.loc[u.key == k, ["left_pct", "right_pct", "y"]] = np.nan
            z = u[u.key != k]
            self.assertEqual(set(a.spread), {models.choose_sd(z)})
            p = models.project(
                u.loc[u.key == k, "left_mean"].to_numpy(), float(a.spread.iloc[0])
            )
            np.testing.assert_allclose(p, a.left_normal)
        # Compare the complete held-group computation against deliberately wrong held outcomes.
        t2 = t.copy()
        k = min(t.key.unique())
        t2.loc[t2.key == k, ["left_pct", "right_pct", "y"]] = 0
        pd.testing.assert_frame_equal(original[0], models.other_models(t2)[0])

    def test_counts_and_harms(self):
        items = check.locked()
        for r in items["counts"]:
            if r["a"] == "":
                self.assertEqual(r["difference_lower"], "")
                continue
            a, b, c, d = [int(r[n]) for n in ("a", "n", "c", "m")]
            self.assertAlmostEqual(float(r["difference"]), 100 * (a / b - c / d))
            self.assertLessEqual(float(r["difference_lower"]), float(r["difference"]))
            self.assertLessEqual(float(r["difference"]), float(r["difference_upper"]))
        for r in items["comparison"]:
            for s in ["left", "right"]:
                self.assertLessEqual(int(r[s + "_serious"]), int(r[s + "_safety_n"]))
                self.assertLessEqual(
                    int(r[s + "_did_not_finish"]), int(r[s + "_started"])
                )
        for a, b in [(-1, 10), (1.2, 3), (3, 2), (2, 2.5)]:
            with self.assertRaises(ValueError):
                check.contrast(a, b, 1, 4)

    def test_improvement_definition(self):
        g = fit.read(OUT / "categories.csv")
        self.assertEqual((len(g), int(g.training_panel.sum())), (14, 7))
        z = g.loc[(g.trial == "NCT01453569") & g.training_panel].iloc[0]
        self.assertEqual((z.better_active, z.left_unchanged, z.left_worse), (42, 35, 6))
        self.assertEqual(
            (z.better_comparator, z.right_unchanged, z.right_worse), (41, 25, 17)
        )
        self.assertAlmostEqual(z.no_decline_difference - z.better_difference, 1000 / 83)
        self.assertTrue((g.better_low_if_excluded <= g.better_difference + 1e-10).all())
        self.assertTrue(
            (g.better_high_if_excluded >= g.better_difference - 1e-10).all()
        )
        self.assertTrue(g.win_percent.between(0, 100).all())
        for v in ([0] * 7, [1] * 6, [0, 0, 0, 4, 1, 0, 4], [1.5, 1.5, 0, 0, 0, 0, 0]):
            with self.assertRaises(ValueError):
                data.global_scale([{"a_n": 3, "a_value": x} for x in v], "a")
        a = fit.read(OUT / "outcomes.csv")
        dad = a[(a.trial == "NCT00814801") & a.endpoint.str.startswith("daily")]
        self.assertEqual(list(dad.paramValue.astype(float)), [1.8, 0.5])
        self.assertTrue(all(dad.ciLowerLimit.astype(float) < 0))

    def test_thresholds(self):
        from responder_thresholds import locked, share

        t = locked()
        self.assertEqual([e["category"] for e in t], ["better", "no decline"])
        self.assertEqual([round(float(e["gap_estimate"]), 1) for e in t], [2.6, 4.2])
        for r in t:
            self.assertLess(float(r["reading_low"]), float(r["gap_estimate"]))
            self.assertLess(float(r["gap_estimate"]), float(r["reading_high"]))
        vals = np.array([5.0, 10.0, 12.0, 13.0, 6.0])
        center, lo, hi = share(vals, 2)
        self.assertAlmostEqual(center, 1500 / 46)
        self.assertAlmostEqual(lo, 1300 / 47)
        self.assertAlmostEqual(hi, 1700 / 45)
        with self.assertRaises(ValueError):
            share(vals, 0)


class Predictions(unittest.TestCase):
    def audit(self, n, g):
        ev.grade(True)
        out = fit.OUT
        x = fit.read(out / "graded.csv")
        self.assertEqual((len(x), x.trial.nunique(), x.key.nunique()), (n, n, g))
        np.testing.assert_allclose(
            x.smooth_3000, (x.smooth_3000_22 + x.smooth_3000_251) / 2
        )
        runs = fit.read(out / "runs.csv")
        self.assertEqual(len(runs), g * 2 * 3 * 3)
        f = fit.read(out / "forecasts.csv")
        self.assertEqual(len(f), n * 2 * 3 * 3)
        self.assertTrue((x.key == x.scope).all())
        self.assertTrue(
            ((x.loose_min - 1e-8 <= x.y) & (x.y <= x.loose_max + 1e-8)).all()
        )
        s = fit.read(out / "errors.csv").query("scope=='all'").set_index("method")
        for name in [ev.METHOD, *ev.SIMPLE, "plain_3000", "unpaired_3000"]:
            losses = [
                sum(abs(v[name] - v.y) for _, v in z.iterrows()) / len(z)
                for _, z in x.groupby("key")
            ]
            self.assertAlmostEqual(s.at[name, "mae"], sum(losses) / len(losses))
            self.assertEqual(s.at[name, "correct"], int((x[name] * x.y > 0).sum()))
            self.assertAlmostEqual(
                s.at[name, "difference"], s.at[ev.METHOD, "mae"] - s.at[name, "mae"]
            )
            self.assertEqual(
                s.at[name, "false_five"], int(((x[name] >= 5) & (x.y < 5)).sum())
            )
            self.assertEqual(
                s.at[name, "missed_five"], int(((x[name] < 5) & (x.y >= 5)).sum())
            )
            self.assertEqual(s.at[name, "groups"], g)
        return s

    def test_forecasts(self):
        self.audit(N, G)


if __name__ == "__main__":
    unittest.main()
