"""Data-free checks for registration, numerical and exposure pitfalls."""

import contextlib
import io
import itertools
import math
import unittest
from unittest.mock import patch

import citations
import consistency
import counts
import coverage_check
import expanded
import linkage
import products
import sensitivity
import verify_extension


class Overlap(unittest.TestCase):
    def test_union_bounds_are_sharp(self):
        for n in range(1, 6):
            unions = {}
            for x, y in itertools.product(range(1 << n), repeat=2):
                unions.setdefault((x.bit_count(), y.bit_count()), set()).add(
                    (x | y).bit_count()
                )
            for (a, b), values in unions.items():
                bottom, top = sensitivity.union_count(a, b, n)
                self.assertEqual(set(range(bottom, top + 1)), values)

    def test_missing_people_and_repeated_events(self):
        result = sensitivity.overlap((2, 4, 1, 3), (2, 4, 0, 3), 5, 4)
        self.assertAlmostEqual(result["min_pp"], 100 * (2 / 5 - 2 / 4))
        self.assertAlmostEqual(result["max_pp"], 100 * (5 / 5 - 1 / 4))

    def test_invalid_overlaps(self):
        for second in [(2, 3, 1, 3), (2, 4, 1, 4), (5, 4, 1, 3)]:
            with self.assertRaises(ValueError):
                sensitivity.overlap((2, 4, 1, 3), second, 5, 4)
        with self.assertRaises(ValueError):
            sensitivity.overlap((2, 4, 1, 3), (2, 4, 1, 3), 3, 4)

    def test_illegal_event_risk(self):
        r = dict(counts.risk(3, 4, 2, 4), measure="events", arm_subtraction=1)
        with self.assertRaises(ValueError):
            verify_extension.risk_row(r)

    def test_observed_sensitivity_comparisons(self):
        x = verify_extension.data("sensitivity")
        self.assertEqual(len(x), 8)
        self.assertTrue(all(float(r["low_pp"]) > 0 for r in x if r["study"] == "amox"))
        worst = [
            r for r in x if r["study"] == "qgst" and "missed treated" in r["assumption"]
        ]
        self.assertEqual(len(worst), 2)
        self.assertTrue(
            all(float(r["difference_pp"]) < 0 < float(r["high_pp"]) for r in worst)
        )


class Quantities(unittest.TestCase):
    def test_anova_via_sums_of_squares(self):
        n = (3, 4, 5)
        m = (1, 4, 7)
        s = (1, 1, 2)
        grand = sum(a * b for a, b in zip(n, m, strict=True)) / sum(n)
        expected = (
            sum(a * (b - grand) ** 2 for a, b in zip(n, m, strict=True))
            / 2
            / ((2 + 3 + 16) / 9)
        )
        f, lo, hi = consistency.anova(n, m, s, 0.005)
        self.assertAlmostEqual(f, expected)
        for d in itertools.product((-0.005, 0.005), repeat=6):
            a = [x + y for x, y in zip(m, d[:3], strict=True)]
            b = [x + y for x, y in zip(s, d[3:], strict=True)]
            score, _, _ = consistency.anova(n, a, b, 0)
            self.assertTrue(lo <= score <= hi)

    def test_anova_near_zero(self):
        x, lo, _ = consistency.anova([3, 4], [1.0, 1.0], [1.0, 2.0], 0.05)
        self.assertEqual((x, lo), (0, 0))
        with self.assertRaises(ValueError):
            consistency.anova([3, 4], [1, 2], [0.01, 0.02], 0.05)

    def test_wald_bound_allows_perfect_anticorrelation(self):
        a = (2, 1, 3)
        b = (0, -1, 1)
        self.assertAlmostEqual(
            consistency.interaction_min_f(a, b, error=0), counts.Z**2
        )
        self.assertLess(consistency.interaction_min_f(a, b), counts.Z**2)
        self.assertEqual(consistency.interaction_min_f(a, a), 0)
        with self.assertRaises(ValueError):
            consistency.interaction_min_f(a, (1, 0, 3))

    def test_change_variance(self):
        args = ([4, 4], [(3, 2), (4, 2)], [(4, 2), (3, 2)])
        change = consistency.changes(*args, 0)
        self.assertEqual(change["change_gap"], 2)
        self.assertAlmostEqual(change["standard_error"], 2)
        self.assertAlmostEqual(consistency.changes(*args, 1)["standard_error"], 0)
        self.assertAlmostEqual(
            consistency.changes(*args, -1)["standard_error"], math.sqrt(8)
        )
        with self.assertRaises(ValueError):
            consistency.changes(*args, -1.01)

    def test_arm_difference_is_signed(self):
        a, b = (-5, 3, 9), (-8, 2, 4)
        x = consistency.crude_continuous("active", a, b)
        y = consistency.crude_continuous("reverse", b, a)
        self.assertAlmostEqual(x["gap"], 3)
        self.assertAlmostEqual(x["se"], math.sqrt(2))
        self.assertAlmostEqual(x["lower"], -y["upper"])
        with self.assertRaises(ValueError):
            consistency.crude_continuous("invalid", a, (1, -2, 4))


class Records(unittest.TestCase):
    def test_control_arm_position_and_combinations(self):
        g = [
            {"id": str(i), "title": s}
            for i, s in enumerate(("Placebo", "Fish oil", "Fish oil plus lipoic acid"))
        ]
        expanded.check_arms(g, "1:0", "fish")
        expanded.check_arms(g, "2:0", "pilot")
        for order in ["0:1", "2:0", "1:2"]:
            with self.assertRaises(ValueError):
                expanded.check_arms(g, order, "fish")

    def test_visit_denominator_in_heading(self):
        metric = {
            "groups": [
                {"id": "0", "title": "Placebo"},
                {"id": "1", "title": "RSG XR 2 mg"},
            ],
            "classes": [{"title": "DAD, W24, n=7,9,10,11"}],
        }
        trial = {"outcomeMeasuresModule": {"outcomeMeasures": [metric]}}
        group = {"id": "rsg2", "nct_id": "NCT00428090", "outcome": "1:0"}
        spec = {
            "index": "0",
            "stratum": "0",
            "endpoint": "dad",
            "measure": "score",
            "outcome": "",
        }
        summary = {"n_treated": 10, "n_control": 10, "denominator": "overall"}
        with patch("extract.outcome", return_value=summary.copy()):
            x = expanded.read_metric(trial, group, spec)
        self.assertEqual(
            (x["n_treated"], x["n_control"], x["denominator"]), (9, 7, "stratum_title")
        )
        for text in ["DAD, W24, n=7,12,10,11", "DAD, W52, n=7,9,10,11"]:
            metric["classes"][0]["title"] = text
            with (
                patch("extract.outcome", return_value=summary.copy()),
                self.assertRaises(ValueError),
            ):
                expanded.read_metric(trial, group, spec)

    def test_incomplete_dates(self):
        for when, expected in [
            ("", "unknown"),
            ("2015", "unknown"),
            ("2015-01", "after"),
            ("2015-02", "same_month"),
            ("2015-02-02", "by"),
            ("2015-02-01", "after"),
            ("2015-03", "by"),
        ]:
            self.assertEqual(linkage.timing("2015-02-02", when), expected)

    def test_shared_paper_preserves_distinct_registrations(self):
        r = {
            "nct_id": "A",
            "pmids_results": "91",
            "pmids_derived": "92|93",
            "results": "0",
        }
        b = {**r, "nct_id": "B", "pmids_derived": ""}
        pairs = citations.catalog([r, b, {**r, "nct_id": "C", "results": "1"}])
        self.assertEqual(len(pairs), 4)
        self.assertEqual([p[0] for p in pairs if p[1] == "91"], ["A", "B"])
        with self.assertRaises(ValueError):
            citations.catalog([r, r])
        with self.assertRaises(ValueError):
            citations.catalog([{**r, "pmids_results": "text"}])

    def test_symmetric_coverage(self):
        good = {
            "queries": "mci|ad",
            "results": "1",
            "product": "1",
            "primary": "memory",
            "secondary": "",
            "names": "",
            "additional_names": "ginkgo",
            "old_actual": "1",
            "status": "COMPLETED",
        }
        base = [good, {**good, "results": "0"}]
        rows = [
            *base,
            {**good, "status": "TERMINATED"},
            {**good, "old_actual": "0"},
            {**good, "product": "0"},
        ]
        out = {(r["query"], r["selection"]): r for r in coverage_check.aggregate(rows)}
        for k in ["mci", "ad", "unique"]:
            x = out[k, "completed_title"]
            self.assertEqual((x["records"], x["posted"], x["no_posting"]), (2, 1, 1))
            self.assertEqual(out[k, "terminated_product_in_window"]["posted"], 1)
            self.assertEqual(out[k, "completed_title_original_name"]["posted"], 0)
            self.assertEqual(out[k, "completed_title_more_names"]["posted"], 1)

    def test_nested_labels_and_units(self):
        key = 332793
        serving = {"minQuantity": 2, "maxQuantity": 2, "unit": "capsules", "order": 1}
        q = {
            "quantity": 100,
            "unit": "mcg",
            "operator": "=",
            "servingSizeQuantity": 2,
            "servingSizeUnit": "capsules",
            "servingSizeOrder": 1,
        }
        child = {"name": "Vitamin K1", "nestedRows": [], "quantity": [q], "forms": []}
        root = {"name": "Blend", "nestedRows": [child]}
        label = {
            "id": key,
            "offMarket": 0,
            "servingSizes": [serving],
            "entryDate": "2020-09-20",
            "ingredientRows": [root],
        }
        (row,) = products.project(label, key)
        self.assertEqual(
            (
                row["component_of"],
                row["amount_per_serving"],
                row["unit"],
                row["units_per_serving"],
            ),
            ("Blend", 100, "mcg", 2),
        )
        for edit in [
            {"offMarket": 1},
            {"ingredientRows": [root, child]},
            {"servingSizes": [{**serving, "maxQuantity": 3}]},
        ]:
            with self.assertRaises(ValueError):
                list(products.project({**label, **edit}, key))
        q["servingSizeQuantity"] = 1
        with self.assertRaises(ValueError):
            list(products.project(label, key))

    def test_offline_replay(self):
        with (
            patch("socket.socket", side_effect=AssertionError("Network attempt")),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            verify_extension.run()


if __name__ == "__main__":
    unittest.main()
