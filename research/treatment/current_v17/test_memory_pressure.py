"""Memory score controls, treatment assignment and sensitivity to incomplete follow-up."""

import unittest

import numpy as np
import pandas as pd

from iteration_scope import local_imports

with local_imports():
    import memory_eval as study
    from memory_eval import CAL, CAN, LIS, rank, surveys, trials


class Tests(unittest.TestCase):
    def test_inputs(self):
        p = rank.panel.frozen()
        self.assertEqual(len(p), 26)
        ix = p.drop_duplicates("molecule").set_index("molecule")
        self.assertEqual(len(ix), 8)
        self.assertNotEqual(ix.loc[CAN, "inchikey"], ix.loc[rank.PRE, "inchikey"])
        self.assertNotEqual(
            ix.loc[rank.ACTIVE, "inchikey"], ix.loc[rank.LOS, "inchikey"]
        )

    def test_units(self):
        p = rank.panel.frozen()
        np.testing.assert_allclose(p.nm, 1000 * p.um, rtol=1e-12)
        self.assertEqual(set(p[p.molecule == LIS].nm), {1000, 200, 5})

    def test_tie(self):
        self.assertEqual(rank.contrast(0.1, 0.1, LIS, CAN), (0, CAN))
        with self.assertRaises(ValueError):
            rank.contrast(float("nan"), 1, LIS, CAN)

    def test_accept_three_arms(self):
        d = [
            {"id": str(i), "title": k}
            for i, k in enumerate(["HCTZ", "ACEI (Lisinopril)", "ARB (Candesartan)"])
        ]
        self.assertEqual(trials.arms(d, trials.AVEC)["2"], CAN)
        with self.assertRaises(ValueError):
            trials.arms(d[:-1], trials.AVEC)
        with self.assertRaises(ValueError):
            trials.arms([d[0], d[0], d[2]], trials.AVEC)

    def test_reject_duplicate_denominators(self):
        with self.assertRaises(ValueError):
            trials.aligned(
                {"a": LIS, "b": CAN}, [{"groupId": "b", "value": 5}] * 2, "value"
            )

    def test_worse_arm(self):
        x = trials.exact(5, 87, 19, 89)
        y = trials.exact(19, 89, 5, 87)
        self.assertAlmostEqual(x["low"], 1 / y["high"], places=9)
        self.assertLess(x["high"], 1)
        self.assertTrue(np.isnan(trials.exact(0, 20, 0, 18)["odds"]))
        with self.assertRaises(ValueError):
            trials.exact(1, 0, 1, 3)

    def test_bounds(self):
        vx = study.scenarios(60, 50, 0.2, 0.3, 0, 100, -5, 2)
        self.assertAlmostEqual(vx["lower"], 60 * 0.8 - 50 * 0.7 - 30)
        self.assertAlmostEqual(vx["upper"], 60 * 0.8 + 20 - 50 * 0.7)
        self.assertAlmostEqual(vx["shift_equal"], 20)
        self.assertAlmostEqual(vx["cand_alone"], 10)
        self.assertAlmostEqual(vx["gap_if_baseline_shifts_repeat"], 8.4)
        self.assertTrue(vx["possible_equal"])

    def test_sign(self):
        x = study.scenarios(70, 90, 0.3, 0.2, 0, 300, 10, 5)
        self.assertAlmostEqual(x["lis_alone"], -10)
        self.assertFalse(x["possible_lis"])
        self.assertTrue(x["possible_cand"])
        self.assertAlmostEqual(x["gap_if_baseline_shifts_repeat"], -18)

    def test_no_missing(self):
        x = study.scenarios(70, 90, 0, 0, 0, 300, 10, 5)
        self.assertFalse(x["reverses"])
        self.assertFalse(x["possible_equal"])
        self.assertAlmostEqual(x["lower"], -20)
        with self.assertRaises(ValueError):
            study.scenarios(70, 90, -0.1, 0, 0, 300, 10, 5)

    def test_unknown_covariance(self):
        u = study.interval(3.24, 3.26, 3.39)
        self.assertTrue(0.87 < u["rho_needed"] < 0.89)
        self.assertLess(u["widest_low"], 0)
        self.assertLess(study.interval(-24.14, 5.46, 5.89)["rho_needed"], -1)
        with self.assertRaises(ValueError):
            study.interval(1, 0, 1)

    def test_surveys_exclude_indicators(self):
        p = pd.DataFrame({"drug": ["losartan", LIS, CAN, "ramipril"], "uses_bp": 1})
        x = surveys.subsets(p)
        self.assertEqual([len(v) for v in x.values()], [2, 4, 2])
        self.assertNotIn("uses_bp", x["named"])
        self.assertEqual(x["named"]["first"].tolist(), [1, 0])
        with self.assertRaises(ValueError):
            surveys.subsets(p.assign(uses_arb=1))
        with self.assertRaises(ValueError):
            surveys.subsets(p.assign(drug="aliskiren"))

    def test_survey_families(self):
        visits = surveys.frozen()
        self.assertEqual(len(visits), 4)
        self.assertTrue(visits.holm.ge(visits.p).all())
        self.assertEqual(set(visits.pair), {"named", "classes"})

    def test_final_grade(self):
        f, reg, r, h = trials.frozen()
        t, shifts, g = study.frozen()
        self.assertEqual(len(g), 21)
        self.assertTrue(g.outcome.eq("unknown").all())
        self.assertFalse(g.advance.any())
        self.assertLess(t.loc[t.measure.eq("TMT B minus A"), "holm"].item(), 0.05)
        self.assertTrue(shifts.reverses.all())
        self.assertEqual(f[f.trial.eq(CAL)].ae.sum(), 24)
        self.assertEqual(len(reg[(reg.trial == CAL) & (reg.measure == "retention")]), 2)
        self.assertFalse(r.duplicated(["trial", "measure", "arm"]).any())
        self.assertEqual(h[h.measure == "low BP"].a.item(), 16)

    def test_no_upgrade_on_new_input(self):
        _, reg, _, _ = trials.frozen()
        with self.assertRaises(ValueError):
            study.grade(None, reg.assign(statistic="MEAN"), None)
        with self.assertRaises(ValueError):
            study.compare(pd.read_csv(study.PAPER), reg.assign(value=1))


if __name__ == "__main__":
    unittest.main()
