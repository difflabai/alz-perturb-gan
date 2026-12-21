"""Check held ingredients, independent arithmetic, comparison counts and reporting."""

import json
import unittest
from math import exp

import numpy as np

from iteration_scope import local_imports, require_local

with local_imports():
    import outside_design as d
    import outside_eval as ev
    import outside_fit as fit
    import outside_join as join
    import outside_patients as safety
    import outside_search as search
require_local(d, fit, ev, join, safety, search)
OUT = search.OUT
read = fit.read
STUDY = search.STUDY
SEEN, N, G, R = {
    "copd": (102, 21, 19, 9),
    "osteo": (17, 1, 1, 1),
    "alz": (38, 25, 23, 2),
}[STUDY]


class Comparisons(unittest.TestCase):
    def test_all_studies_have_a_decision(self):
        s = search.rows(search.SCREEN)
        t = search.rows(OUT / "review.csv")
        self.assertEqual(len(s), SEEN)
        self.assertEqual(len(t), SEEN)
        self.assertCountEqual([v["trial"] for v in s], [v["trial"] for v in t])
        self.assertTrue(all(v["role"] in {"primary", "omit"} for v in t))
        self.assertTrue(all(v["note"].strip() for v in t if v["role"] == "omit"))
        self.assertEqual(
            {v["trial"] for v in t},
            {v["trial"] for v in search.rows(OUT / "records.csv")},
        )
        self.assertEqual(len({v["trial"] for v in s}), SEEN)

    def test_study_and_treatment_separation(self):
        q = d.locked()
        self.assertEqual(len(q), N)
        self.assertEqual(len({v["key"] for v in q}), G)
        self.assertEqual(len({v["scope"] for v in q}), R)
        train = search.rows(d.TRAIN)
        self.assertFalse({v["trial"] for v in q} & {v["trial"] for v in train})
        runs = read(OUT / "runs.csv")
        self.assertEqual(len(runs), R * 2 * 3 * 3)
        for row, k in d.splits():
            excluded = set(k.split("|"))
            kept = [v for v in train if v["drug"] not in excluded]
            sub = runs[runs.scope == k]
            self.assertEqual(len(sub), 18)
            self.assertNotIn(row["drug"], {v["drug"] for v in kept})
            self.assertEqual(set(sub.trials), {len(kept)})
            self.assertEqual(set(sub.drugs), {len({v["drug"] for v in kept})})

    def test_locked_forecasts_and_arithmetic(self):
        ev.grade(True)
        x = read(OUT / "graded.csv")
        y = read(OUT / "observations.csv").set_index("trial")
        q = read(OUT / "query.csv").set_index("trial")
        self.assertEqual((len(x), x.trial.nunique()), (N, N))
        np.testing.assert_allclose(y.loc[x.trial, "scaled"], x.y)
        np.testing.assert_allclose(q.loc[x.trial, "x"], x.x)
        np.testing.assert_allclose(
            x.smooth_3000, (x.smooth_3000_22 + x.smooth_3000_251) / 2
        )
        scores = read(OUT / "errors.csv").query("scope=='all'").set_index("method")
        for name in [ev.METHOD, *ev.SIMPLE, "plain_3000", "unpaired_3000"]:
            losses = [
                sum(abs(r[name] - r.y) for _, r in rows.iterrows()) / len(rows)
                for _, rows in x.groupby("key")
            ]
            self.assertAlmostEqual(scores.at[name, "mae"], sum(losses) / len(losses))
            self.assertEqual(scores.at[name, "correct"], int((x[name] * x.y > 0).sum()))
            self.assertAlmostEqual(
                scores.at[name, "difference"],
                scores.at[ev.METHOD, "mae"] - scores.at[name, "mae"],
            )
            if G == 1:
                self.assertEqual(scores.at[name, "upper"], "")
        self.assertEqual(
            json.loads((OUT / "evaluation.json").read_text())["scopes"]["all"][
                "groups"
            ],
            G,
        )

    def test_dropouts_are_separate(self):
        ids = {v["trial"] for v in d.locked()} | set(safety.EXTRA[STUDY])
        records = search.rows(OUT / "events.csv")
        self.assertEqual({v["trial"] for v in records}, ids)
        self.assertTrue(all(0 <= int(v["people"]) <= int(v["n"]) for v in records))
        self.assertTrue(
            all(
                v["trial"] in ids and int(v["people"]) >= 0
                for v in search.rows(OUT / "flow.csv")
            )
        )
        for v in (-1, 1.5):
            with self.assertRaises(ValueError):
                safety.count(v)

    def test_fracture_math(self):
        row = {"left_value": 0, "left_n": 10, "right_value": 2, "right_n": 14}
        z = join.fracture(row)
        self.assertAlmostEqual(exp(-z["scaled"]), (0.5 / 10.5) / (2.5 / 12.5))
        self.assertLess(z["difference_lower"], z["difference"])
        self.assertLess(z["difference"], z["difference_upper"])
        for p, k in [(0, 0), (-1, 2), (11, 2), (2, 2.5)]:
            with self.assertRaises(ValueError):
                join.fracture(dict(row, left_value=p, right_value=k))

    def test_multiple_arms_and_visits(self):
        with local_imports():
            import outside_impact as impact
        require_local(impact)
        impact.run(None, None, True)
        a = read(OUT / "ambar.csv")
        self.assertEqual(a.daily_left_n.iloc[:3].sum(), a.daily_left_n.iloc[3])
        self.assertAlmostEqual(a.daily_change.iloc[3], 3.5)
        self.assertEqual(read(OUT / "graded.csv").trial.eq(impact.AMBAR).sum(), 1)
        f = read(OUT / "arm_events.csv")
        self.assertEqual(f.n.iloc[:2].tolist(), [79, 86])
        x = read(OUT / "other_predictions.csv")
        self.assertEqual(list(x.iloc[0][["y_n", "y_n0"]]), [2, 5])
        self.assertAlmostEqual(x.y.iloc[2], -x.y.iloc[3])
        self.assertAlmostEqual(x.forecast.iloc[2], x.forecast.iloc[3])
        self.assertEqual(
            read(OUT / "influence.csv").trials.iloc[:5].tolist(), [25, 23, 15, 10, 3]
        )


if __name__ == "__main__":
    unittest.main()
