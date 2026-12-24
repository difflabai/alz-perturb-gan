"""Dose-form and direction checks for direct comparisons. Public aggregates only."""

import math
import unittest
from decimal import Decimal

import direct_evidence as calc
import direct_sources as src
import extract
import verify_direct


class DirectTest(unittest.TestCase):
    def setUp(self):
        self.data = calc.index()
        self.events = {
            (r["trial"], r["endpoint"]): r
            for r in extract.tsv(src.FOLDER / "events.tsv")
        }
        self.result = {
            (r["trial"], r["measure"], r["visit"]): r
            for r in calc.visit_contrasts(self.data)
        }

    def test_positive_always_favors_g_for_function(self):
        uk = self.result["uk", "Bristol", "52 weeks"]
        self.assertAlmostEqual(uk["oriented_change"], 0.21)
        self.assertAlmostEqual(uk["change_per_100"], 0.35)
        self.assertAlmostEqual(uk["se"], math.hypot(0.71, 0.74))
        self.assertLess(uk["low"], 0)
        self.assertGreater(uk["high"], 1.8)
        self.assertAlmostEqual(
            self.result["uk", "MMSE", "52 weeks"]["oriented_change"], 1.06
        )
        china = self.result["china", "ADCS-ADL", "16 weeks"]
        self.assertAlmostEqual(china["oriented_change"], -1.1)
        self.assertAlmostEqual(china["se"], math.hypot(12.1, 10.1) / math.sqrt(99))

    def test_end_and_change_are_distinct(self):
        row = self.result["japan", "FAQ", "12 months"]
        self.assertEqual(row["interval_for"], "end")
        self.assertAlmostEqual(row["estimate"], -3.3)
        self.assertAlmostEqual(row["oriented_change"], -4.4)
        self.assertLess(row["low"], 0)
        self.assertGreater(row["high"], 0)

    def test_ambiguous_scale_gets_no_score(self):
        row = self.result["memantine", "ADL", "24 weeks"]
        self.assertAlmostEqual(row["raw_change_g_minus_d"], -0.41)
        self.assertEqual(
            [row[k] for k in ("oriented_change", "estimate", "low", "high")], [""] * 4
        )

    def test_illegal_baseline_or_sd(self):
        for key, value in [("n_d", "88"), ("d_spread", "0")]:
            trial = ("uk", "Bristol", "52 weeks")
            bad = {**self.data, trial: {**self.data[trial], key: value}}
            with self.assertRaises(ValueError):
                list(calc.visit_contrasts(bad))
        del self.data["japan", "FAQ", "entry"]
        with self.assertRaises(ValueError):
            list(calc.visit_contrasts(self.data))

    def test_paired_uncertainty(self):
        for r in (-1.1, 1.1, float("nan")):
            with self.assertRaises(ValueError):
                calc.conditional(1, 1, 1, 1, r)
        self.assertEqual(calc.conditional(1, 2, 3, 4, 1)["se"], 2)
        self.assertEqual(calc.conditional(1, 2, 3, 4, -1)["se"], 6)
        limits = list(calc.bristol(self.data))
        self.assertLess(max(r["high"] for r in limits), 6)
        allowed = [r for r in calc.paired(self.data) if r["consistent_with_g_p"]]
        self.assertEqual(len(allowed), 8)
        self.assertEqual(sum(a["high_df18"] < 0 for a in allowed), 5)
        self.assertTrue(
            all(
                q["low_df18"] < q["low"] and q["high_df18"] > q["high"] for q in allowed
            )
        )

    def test_attrition_stays_separate_from_death(self):
        flow = list(calc.uk_counts(self.events))
        d = {r["outcome"]: r for r in flow}
        self.assertEqual(
            (d["nonfatal_exit"]["treated"], d["nonfatal_exit"]["control"]), (17, 17)
        )
        scenarios = list(calc.uk_tipping(self.data, flow))
        self.assertAlmostEqual(
            scenarios[0]["required_extra_loss_per_exit"], 0.21 * 97 / 17
        )
        self.assertEqual(d["ae_or_death"]["control"], 14)
        self.assertEqual(int(self.events["uk", "stopped_ae"]["control"]), 12)
        self.events["uk", "deaths"]["n_control"] = "88"
        with self.assertRaises(ValueError):
            list(calc.uk_counts(self.events))

    def test_japan_missing(self):
        boundaries = list(calc.unobserved(self.data, self.events))
        self.assertAlmostEqual(
            boundaries[1]["required_gap_among_missing"], 4.4 * 19 / 6
        )
        self.events["japan", "incomplete"]["treated"] = "7"
        with self.assertRaises(ValueError):
            list(calc.unobserved(self.data, self.events))

    def test_rounding_is_not_imputation(self):
        self.assertEqual(calc.rounding(117, "48"), [56])
        self.assertEqual(calc.rounding(117, "47"), [55])
        self.assertEqual(calc.rounding(25, "25"), [])
        self.assertEqual(calc.rounding(8, "13"), [1])
        self.assertEqual(calc.rounding(8, "12.5"), [1])
        self.assertEqual(calc.rounding(500, "1"), [3, 4, 5, 6, 7])
        self.assertEqual(calc.rounding(500, "1.0"), [5])
        with self.assertRaises(ValueError):
            calc.rounding(0, "25")

    def test_cost_is_a_scenario(self):
        rows = list(calc.cost_scenarios())
        self.assertEqual([r["regained"] for r in rows], list(range(10)))
        for r in rows:
            self.assertGreater(r["all_missing_counted_nonadherent"], 0)
            self.assertLess(r["minimum_pp"], 0)
            self.assertGreater(r["maximum_pp"], 0)
        self.assertAlmostEqual(rows[-1]["assessed_only"], 100 * (14 / 54 - 18 / 59))
        self.assertLess(rows[-1]["all_missing_counted_nonadherent"], 1)

    def test_price_units_and_totals(self):
        rows = {(r["market"], r["id"]): r for r in calc.prices()}
        self.assertEqual(rows["US", "galantamine"]["units_per_day"], 2)
        self.assertEqual(rows["US", "galantamine_er"]["units_per_day"], 1)
        self.assertEqual(rows["England", "galantamine"]["items"], "1")
        self.assertEqual(calc.money(Decimal("0.125")), "0.13")
        all_rows = verify_direct.rows("presentations")
        calc.check_presentation_totals(all_rows)
        with self.assertRaises(ValueError):
            calc.check_presentation_totals(all_rows[:-1])
        with self.assertRaises(ValueError):
            calc.check_presentation_totals(all_rows + all_rows)

    def test_multiplicity_keeps_the_full_event_family(self):
        rows = list(calc.risks(self.events))
        self.assertEqual(len(rows), 40)
        self.assertEqual(sum(r["fisher"] < 0.05 for r in rows), 3)
        self.assertTrue(all(r["holm"] > 0.15 for r in rows))
        estimate = self.result["europe", "DAD", "12 weeks carried forward"]
        self.assertAlmostEqual(estimate["oriented_change"], -1.9)
        self.assertEqual(estimate["low"], "")

    def test_no_results_filter(self):
        self.assertEqual(len(src.registrations()), 7)
        self.assertEqual(len(src.get_ids()), 221)
        verify_direct.scope()


if __name__ == "__main__":
    unittest.main()
