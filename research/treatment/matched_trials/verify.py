"""Offline mathematical and source consistency tests."""

import math
import unittest

from analysis_core import Z, average, read, study


class Checks(unittest.TestCase):
    def test_two_study_formula(self):
        a = study("one", "x", "dose", 1, 1 - Z, 1 + Z)
        b = study("two", "x", "dose", 5, 5 - Z, 5 + Z)
        result = average("x", [a, b])
        self.assertAlmostEqual(result["common"], 3)
        self.assertAlmostEqual(result["common_high"], 3 + Z / math.sqrt(2))
        self.assertAlmostEqual(result["tau_squared"], 7)
        self.assertAlmostEqual(result["varying_high"], 3 + 2 * 12.706204736, places=6)
        with self.assertRaises(ValueError):
            average("x", [a, a])
        with self.assertRaises(ValueError):
            average("x", [a, {**b, "strength": "other"}])

    def test_on_log_scale(self):
        a = study("one", "x", "dose", 0.5, 0.25, 1.0, "ratio")
        b = study("two", "x", "dose", 2.0, 1.0, 4.0, "ratio")
        result = average("x", [a, b])
        self.assertAlmostEqual(result["common"], 1)
        self.assertAlmostEqual(result["first_vs_second"], 0.25)
        self.assertAlmostEqual(result["common_high"] * result["common_low"], 1.0)

    def test_results(self):
        output = read("combined.csv")
        for r in output:
            group = [
                {
                    **s,
                    "analysis_value": float(s["analysis_value"]),
                    "standard_error": float(s["standard_error"]),
                }
                for s in read("effects.csv")
                if s["outcome"] == r["outcome"] and s["strength"] == r["strength"]
            ]
            result = average(r["outcome"], group)
            for field in (
                "common",
                "common_high",
                "common_low",
                "varying",
                "varying_high",
                "varying_low",
                "tau_squared",
                "q",
            ):
                self.assertTrue(
                    math.isclose(
                        result[field], float(r[field]), abs_tol=3e-6, rel_tol=1e-6
                    )
                )
        self.assertEqual(len(read("picks.csv")), 33)

    def test_scores(self):
        rows = read("scores.csv")
        self.assertEqual(len(rows), 18)
        self.assertEqual(
            {r["outcome"] for r in rows if r["week"] == "24"},
            {"DAD", "ADAS-Cog", "CIBIC+"},
        )
        self.assertEqual(
            {r["outcome"] for r in rows if r["week"] == "48"},
            {"DAD", "ADAS-Cog", "CDR-SB"},
        )
        daily = [r for r in rows if r["outcome"] == "DAD" and r["week"] == "48"]
        self.assertEqual(
            sum(
                int(r["treated_n"])
                + (int(r["placebo_n"]) if r["strength"] == "2 mg" else 0)
                for r in daily
            ),
            2168,
        )
        self.assertTrue(all(float(r["low"]) <= 0 <= float(r["high"]) for r in daily))

    def test_zero_counts_and_symmetry(self):
        from risk import difference, wilson

        self.assertAlmostEqual(wilson(0, 100)[1], 0.0369935, places=6)
        zero = difference(0, 100, 3, 105)
        self.assertAlmostEqual(zero[0], -3 / 105)
        self.assertTrue(zero[1] < zero[0] < zero[2])
        reverse = difference(3, 105, 0, 100)
        self.assertAlmostEqual(reverse[1], -zero[2])
        self.assertAlmostEqual(reverse[2], -zero[1])
        with self.assertRaises(ValueError):
            wilson(8, 4)


if __name__ == "__main__":
    unittest.main()
