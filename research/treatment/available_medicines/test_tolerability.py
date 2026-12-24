"""Tests for counting people once, safety coverage and what aggregates can identify."""

from __future__ import annotations

import itertools
import unittest
from dataclasses import replace

import adverse
import diagnoses
import resveratrol_check as rv
from registry import read_csv


class EventTests(unittest.TestCase):
    def test_exact_probabilities(self):
        for n, m in itertools.product(range(1, 8), repeat=2):
            for x, y in itertools.product(range(n + 1), range(m + 1)):
                self.assertEqual(
                    adverse.fisher(x, n, y, m), diagnoses.exact(x, n, y, m)
                )
        with self.assertRaises(ValueError):
            adverse.fisher(0, 0, 0, 4)

    def test_holm_order_ties_bounds(self):
        self.assertEqual(adverse.holm([]), [])
        self.assertEqual(adverse.holm([0.5, 0.01, 0.01, 0, 1]), [1, 0.04, 0.04, 0, 1])
        self.assertEqual(adverse.holm([0.01, 0.8, 0, 0.01, 0.5]), [0.04, 1, 0, 0.04, 1])
        self.assertEqual(adverse.holm([0.01, 0.012, 0.016]), [0.03, 0.03, 0.03])
        for p in (-1, 1.1, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                adverse.holm([p])

    def test_family_includes_zero_and_other_severity(self):
        s = {
            "comparison": "a",
            "kind": "serious",
            "index": 0,
            "treated": 7,
            "n_treated": 25,
            "control": 0,
            "n_control": 25,
        }
        rows = [s, {**s, "kind": "other", "treated": 0}, {**s, "comparison": "b"}]
        x, y, z = adverse.evaluate(rows)
        self.assertEqual(y["p"], 1)
        self.assertAlmostEqual(x["pair_holm"], x["p"] * 2)
        self.assertEqual(z["pair_holm"], z["p"])
        self.assertAlmostEqual(x["all_holm"], x["p"] * 3)
        self.assertEqual(x["all_holm"], z["all_holm"])

    def test_counts_are_people_at_the_threshold(self):
        s = {
            "comparison": "a",
            "kind": "serious",
            "index": 0,
            "treated": 1,
            "n_treated": 100,
            "control": 0,
            "n_control": 100,
            "events_treated": 20,
        }
        rows = [
            s,
            {**s, "kind": "other"},
            {**s, "kind": "other", "index": 1, "treated": 0, "control": 5},
            {**s, "index": 1, "n_treated": 101},
        ]
        outputs = adverse.evaluate(rows)
        self.assertEqual([v["size"] for v in outputs], [True, False, True, False])
        self.assertEqual(outputs[0]["difference_pp"], 1)
        self.assertEqual(outputs[2]["difference_pp"], -5)

    def test_inputs_and_categories(self):
        rows = read_csv(adverse.DEST / "terms.csv")
        meta = read_csv(adverse.DEST / "arms.csv")
        self.assertEqual(len(adverse.validate(rows, meta)), 13)
        for changed in [
            rows[:-1],
            rows + [rows[0]],
            [{**rows[0], "events_treated": "0"}, *rows[1:]],
        ]:
            with self.assertRaises(ValueError):
                adverse.validate(changed, meta)
        for col, v in [
            ("treated_arm", "inverted"),
            ("threshold_percent", "8"),
            ("serious_treated", "1"),
            ("other_treated", "0"),
        ]:
            with self.assertRaises(ValueError):
                adverse.validate(rows, [{**meta[0], col: v}, *meta[1:]])

    def test_empty_is_different_from_zero(self):
        meta = read_csv(adverse.DEST / "arms.csv")
        out = {r["comparison"]: r for r in meta}
        self.assertEqual(out["twins"]["serious_terms"], "")
        self.assertEqual(out["memory"]["serious_terms"], "0")
        self.assertEqual(out["memory"]["serious_n_treated"], "8")

    def test_unique_arm_ids(self):
        g = {"id": "demo", "events": "0:1", "nct_id": "NCT00000001"}
        module = {"eventGroups": [{"id": "same"}, {"id": "same"}]}
        with self.assertRaisesRegex(ValueError, "Same group"):
            adverse.totals(g, {"resultsSection": {"adverseEventsModule": module}})


class MissingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        (cls.a, cls.b), cls.idx = rv.checks(adverse.DEST)

    def test_missing_directions(self):
        scenario = {r["case"]: r["gap"] for r in rv.missing(self.a, self.b)}
        self.assertAlmostEqual(scenario["same"], 2.9)
        self.assertAlmostEqual(scenario["five_more"], 2.275)
        self.assertLess(scenario["five_less_control"], 2.34)
        self.assertGreater(scenario["five_both"], 2.9)
        t = list(rv.thresholds(self.a, self.b))
        self.assertAlmostEqual(t[0]["extra_loss_treated"], 4.48)
        self.assertAlmostEqual(t[1]["extra_loss_control"], -4.4)
        self.assertAlmostEqual(t[-3]["extra_loss_treated"], 23.2)

    def test_death_is_a_separate_assumption(self):
        r = {(v["measure"], v["case"]): v for v in rv.death(self.a, self.b)}
        self.assertEqual(r["survivors", "same_as_observed"]["change_difference"], "")
        self.assertAlmostEqual(
            r["survivors", "same_as_observed"]["final_difference"], 6.1
        )
        self.assertAlmostEqual(
            r["composite", "unfavorable"]["final_treated"], 56 * 57.4 / 64
        )
        self.assertAlmostEqual(
            r["survivors", "unfavorable"]["final_treated"], 56 * 57.4 / 63
        )
        self.assertLess(r["composite", "unfavorable"]["change_difference"], 0)
        self.assertGreater(r["composite", "favorable"]["change_difference"], 0)
        with self.assertRaises(ValueError):
            replace(self.a, died=9)

    def test_infeasible_moments(self):
        with self.assertRaises(ValueError):
            rv.covariance(replace(self.a, change_sd=62), self.b, None)
        with self.assertRaises(ValueError):
            self.b.conditional_sd(50)
        with self.assertRaises(ValueError):
            replace(self.b, end=55)
        with self.assertRaises(ValueError):
            self.b.final(79, False)
        with self.assertRaises(ValueError):
            self.a.hypothetical(100)
        with self.assertRaises(ValueError):
            list(rv.thresholds(replace(self.a, died=0, seen=self.a.n), self.b))

    def test_conditional_effect_is_not_identified(self):
        a = rv.covariance(self.a, self.b, None)
        b = rv.covariance(self.a, self.b, 25)
        self.assertAlmostEqual(a["contrast"], 4.04694949149)
        self.assertGreater(abs(b["contrast"] - a["contrast"]), 0.5)
        self.assertLess(a["lower"], 0)
        self.assertLess(b["lower"], 0)

    def test_symptoms_cannot_explain_every_digestive_event(self):
        d, p = rv.digestive(self.idx)
        self.assertEqual((d["both_min"], d["both_max"]), (13, 14))
        self.assertEqual((p["either_max"], p["neither_in_gi_min"]), (12, 6))
        invalid = {**self.idx, ("us", "gi"): {"treated": 20, "control": 10}}
        with self.assertRaises(ValueError):
            list(rv.digestive(invalid))

    def test_combination_counts(self):
        x, y = rv.event_check()
        self.assertGreater(x["largest_table_row"], x["text_events"])
        self.assertEqual(y["sum_table_rows"], y["text_events"])
        self.assertEqual(x["sum_table_rows"], 21)

    def test_exposure_units(self):
        row = rv.exposure()
        self.assertAlmostEqual(row["csf_nm"], 450 / 228.247)
        self.assertAlmostEqual(row["ratio"], 12500 * 228.247 / 450)


if __name__ == "__main__":
    unittest.main()
