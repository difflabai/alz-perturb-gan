"""Keep shared comparators separate and use the right population in every calculation."""

import json
import unittest

import numpy as np

from iteration_scope import local_imports, require_local

with local_imports():
    import dad_clinical as clinical
    import dad_data as data
    import dad_directions as directions
    import dad_eval as grade
    import dad_fit as model
    import dad_screen as screen
    from dad_data import GL, JP, OUT, RSG, SAM, read
require_local(data, screen, clinical, grade, directions, model)


def rows(k):
    return read(OUT / (k + ".csv"))


class TestDailySkills(unittest.TestCase):
    def test_fingerprints(self):
        model.locked()
        screen.run(True)
        clinical.run(None, True)
        grade.run(True)
        directions.run(True)
        self.assertEqual(
            data.receipt(), json.loads((OUT / "selection.json").read_bytes())
        )

    def test_studies(self):
        t = rows("pairs")
        self.assertEqual(t[t.role == "primary"].trial.nunique(), 11)
        self.assertEqual(t.trial.nunique(), 11)
        self.assertEqual(t.key.nunique(), 8)
        w = rows("query")
        self.assertEqual(len(w), 23)
        self.assertTrue(w.trial.is_unique)
        self.assertFalse(set(rows("training").key) & set(w.key))
        self.assertFalse(set(rows("training").trial) & set(t.trial))
        for k in ["x", "y"]:
            np.testing.assert_allclose(
                t[k + "_sign"] * 100 * t[k + "_original"] / t[k + "_maximum"],
                t[k],
                atol=1e-12,
            )
        self.assertTrue(t[t.trial == GL].x_sign.eq(1).all())
        self.assertTrue(t[t.trial != GL].x_sign.eq(-1).all())
        self.assertTrue(
            t.loc[t.trial == "NCT00348309", "x_label"].str.startswith("Full pop").all()
        )
        self.assertTrue(
            t.loc[t.trial == RSG, "x_title"].str.contains("Full Population").all()
        )
        self.assertFalse(
            t.loc[t.trial == RSG, "x_title"].str.contains("Negative").any()
        )
        self.assertEqual(set(t[t.trial == "NCT00722046"].y_level), {"90"})
        self.assertTrue(
            t.loc[t.trial == "NCT04770220", "y_title"].str.contains("DAD").all()
        )

    def test_endpoints(self):
        p = rows("pairs")
        a = p.query("role=='donepezil'").set_index("trial")
        self.assertEqual(a.loc[RSG, "y_active_n"], 55)
        self.assertEqual(a.loc[RSG, "y_control_n"], 129)
        self.assertEqual(a.loc[SAM, "y_row_type"], "final")
        self.assertLess(a.loc[SAM, "y_display_difference"], 0)
        self.assertAlmostEqual(a.loc[SAM, "y"], 3.4)
        self.assertAlmostEqual(a.loc[RSG, "y"], 3.6)
        self.assertAlmostEqual(
            p.loc[(p.trial == JP) & (p.active_id == 2), "y"].item(), 0.5
        )
        with self.assertRaises(ValueError):
            clinical.combine(p[p.trial != RSG])
        bad = p.copy()
        bad.loc[bad.trial == RSG, "y_level"] = "90"
        with self.assertRaises(ValueError):
            clinical.combine(bad)
        v = clinical.combine(p)
        mean = v.iloc[0]
        self.assertAlmostEqual(
            mean.estimate, (3.6 / 7.9**2 + 3.4 / 7**2) / (1 / 7.9**2 + 1 / 7**2)
        )
        self.assertGreater(mean.low, 0)
        self.assertLess(v[v.tau == 2].low.item(), 0)
        self.assertTrue(v[v.studies == 1].low.lt(0).all())

    def test_deaths(self):
        z = rows("safety")
        s = z[z.trial == GL].set_index("arm")
        self.assertEqual(s.entered.sum(), 2045)
        self.assertEqual(s.completed.sum(), 661)
        self.assertEqual(s.death_outcome.tolist(), ["56", "33"])
        self.assertEqual(s.death_exit.tolist(), ["41", "29"])
        self.assertEqual(z[z.trial == JP].death_outcome.tolist(), [""] * 3)
        self.assertEqual(s.closure.astype(int).sum(), 830)
        self.assertEqual(
            z[z.trial == clinical.PATCH].death_exit.tolist(), ["1", "1", "0"]
        )
        self.assertEqual(z[z.trial == SAM].death_exit.tolist(), ["0", "1"])
        self.assertEqual(s.serious.tolist(), [123, 129])
        self.assertEqual(z[z.trial == SAM].safety_n.tolist(), [106, 104])
        self.assertNotEqual(s.completed.sum(), rows("function").iloc[0].active_n)
        self.assertTrue((z.entered == z.incomplete + z.completed).all())
        with self.assertRaises(ValueError):
            clinical.wilson(10, 9)

    def test_safety(self):
        r = rows("risks")
        self.assertEqual(len(r[r.field == "serious"]), 7)
        self.assertEqual(set(r[r.field == "death_outcome"].trial), {RSG, GL})
        self.assertEqual(
            set(r[r.field == "otherEvents Nausea"].trial), {JP, GL, clinical.PATCH}
        )
        n = r[(r.field == "otherEvents Nausea") & (r.trial == GL)].iloc[0]
        self.assertEqual([n.active, n.placebo], [85, 24])
        d = clinical.difference(n.placebo, n.m, n.active, n.n)
        self.assertAlmostEqual(n.high, -d["low"])
        self.assertAlmostEqual(n.low, -d["high"])
        self.assertTrue(r.low.le(r.extra).all() and r.high.ge(r.extra).all())
        self.assertTrue(rows("function").query("trial==@GL").low.gt(0).all())
        self.assertEqual(
            rows("care").query("endpoint=='institution'").active.tolist(), [0, 6]
        )

    def test_fair_comparison(self):
        values = rows("predictions")
        v = values[values.role == "primary"]
        name = grade.METHOD
        self.assertEqual((v[name] * v.y > 0).sum(), 10)
        self.assertEqual((v[name] * v.x > 0).sum(), 11)
        mae = (v[name] - v.y).abs().groupby(v.key).mean().mean()
        reports = rows("errors")
        self.assertAlmostEqual(
            reports[(reports.method == name) & (reports.scope == "primary")].mae.item(),
            mae,
        )
        self.assertGreater(mae, (v.local - v.y).abs().groupby(v.key).mean().mean())
        self.assertTrue((rows("directions").correct == 10).all())
        with self.assertRaises(ValueError):
            grade.check_scope(values, [name], "bad")
        bad = values.copy()
        bad.loc[bad.role == "donepezil", "placebo_id"] = 99
        with self.assertRaises(ValueError):
            directions.pairs(bad)
        r = rows("ranking")
        self.assertEqual(r[r.chosen].groupby("pool").drug.count().tolist(), [4, 4])
        self.assertEqual(
            r.query(
                "pool=='all' and method=='balanced_generated' and chosen"
            ).drug.item(),
            "rosiglitazone",
        )
        self.assertEqual(
            r.query(
                "pool=='existing' and method=='balanced_generated' and chosen"
            ).drug.item(),
            "galantamine",
        )


if __name__ == "__main__":
    unittest.main()
