"""Regressions for selection, finite menus and the cross-disease comparison."""

import unittest
from fractions import Fraction as F
from itertools import combinations

from cost import check_plan, minimum
from measurements import STUDY, Level, load, local, read
from menu import best, compare, compatible, concern, unique_level
from minimum import BLOCKED, additional, brute_single, cost, supported
from schedule_pairs import check_joint, table
from windows import CLEAR, flags, select


def mock(d, ok=True):
    return Level(d, ok, ok, "clear", d, 2, None, None, None, None, None, None, 0.1, 0.1)


class Plan(unittest.TestCase):
    def test_selection(self):
        self.assertEqual(select([], 1), (None, None))
        self.assertEqual(select({1, 2, 3}, 3), (3, 1))
        self.assertEqual(select({1, 2, 3}, 2), (2, 1))
        self.assertEqual(select({1, 2, 3}, 1), (1, None))
        self.assertFalse(compatible((2, 1), {3}, 2, 3))
        self.assertTrue(compatible((2, 1), {3}, 2, 2.9))
        self.assertFalse(compatible((2, 0.2), {1}, 2, 2))
        self.assertFalse(unique_level(1.1, [1]))
        self.assertTrue(unique_level(1.1001, [1]))

    def test_favorable_does_not_count_twice(self):
        self.assertEqual(cost({1}, {1}, [(1, 1)]), (1, 1, 1))
        self.assertEqual(cost({1}, set(), [(1, 1)]), (BLOCKED,) * 3)
        self.assertEqual(cost({1}, set(), [(2, 2)]), (2, 2, 2))
        self.assertEqual(cost({1, 2}, {1}, [(3, 3)]), (1, 1, 1))
        self.assertEqual(cost({1, 2}, {2}, [(2, 2)]), (BLOCKED,) * 3)
        self.assertEqual(cost({1, 2}, {1, 2}, [(2, 2)]), (0, 0, 0))
        self.assertEqual(cost({10}, set(), [(11, 11)]), (BLOCKED,) * 3)
        self.assertEqual(cost({10}, set(), [(11, 11)], None), (2, 2, 2))
        self.assertEqual(cost({1, 2}, {2}, [("2.0000000000000001", 3)]), (2, 2, 2))

    def test_every_small_grid(self):
        grid = [F(n, 8) for n in (1, 2, 3, 4, 7, 8)]
        for n in range(len(grid) + 1):
            for prior in combinations(grid, n):
                for size in range(n + 1):
                    for good in combinations(prior, size):
                        for cap in (F(1, 2), F(7, 8), F(1)):
                            want = brute_single(prior, good, cap)
                            self.assertEqual(
                                additional(set(prior), set(good), [(cap, cap)]),
                                (want,) * 3,
                            )

    def test_gap_between_publications(self):
        self.assertEqual(cost({3}, {3}, [(2, 2), (4, 4)]), (BLOCKED, 2, 2))
        self.assertEqual(cost({3}, set(), [(2, 2), (4, 4)]), (BLOCKED, 3, 2))
        self.assertEqual(cost({3}, set(), [(2, 4)]), (BLOCKED, BLOCKED, 2))
        self.assertTrue(supported({3}, set(), [(2, 2), (4, 4)], (1, 2, 4)))
        self.assertFalse(supported({3}, set(), [(2, 4)], (1, 2, 4)))
        self.assertFalse(supported({3}, set(), [(2, 2), (4, 4)], (1, 2, 4), fixed=True))
        self.assertFalse(supported({3}, set(), [(2, 2), (4, 4)], (1, 2, 3)))
        for invalid in ([(0, 2)], [(2, 1)], []):
            with self.assertRaises(ValueError):
                cost({1}, set(), invalid)

    def test_reading_changes_the_plan(self):
        d = {3: mock(3, False)}
        refs = [{"free_min_uM": "6", "free_max_uM": "7"}]
        original = check_plan(d, (6, 1, {6, 1}), refs)
        self.assertEqual(original["low_at_min"], 3)
        self.assertEqual(original["keeps_pair"], 0)
        self.assertEqual(original["prior_gene_miss"], 1)
        self.assertEqual(original["planned_gene_match_possible"], 0)
        self.assertEqual(minimum(d, refs)["joint"], 2)

    def test_growth_reuse_and_warnings(self):
        from dataclasses import replace

        a, b = mock(2), mock(1)
        self.assertTrue(flags(a, b)["strict_lab"])
        self.assertFalse(flags(a, replace(b, anchor=2))["strict_lab"])
        self.assertFalse(flags(a, replace(b, plates=1))["strict_lab"])
        self.assertFalse(flags(a, replace(b, corroborated=False))["strict_lab"])
        self.assertEqual(concern([(4, "x"), (0.49999, "y")], 2, 1), "x")
        self.assertFalse(concern([(4.1, "x")], 2, 1))
        options = [
            {"high": 4, "low": 2, "n_screens": 2, "old_pair": 0, "eligible": 1},
            {"high": 3, "low": 1, "n_screens": 1, "old_pair": 1, "eligible": 1},
        ]
        self.assertEqual(best(options)["high"], 3)
        clean = [
            dict(
                **r,
                half_peak=1,
                other_estimates=1,
                sanger_warning="",
                hold="",
                screens="test",
                missed_between=int(r["old_pair"]),
            )
            for r in options
        ]
        self.assertEqual(compare(clean)["comparison_high"], 4)
        self.assertEqual(compare(clean)["no_intervening_miss"], 1)


class Replay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cohort, cls.refs, cls.data = load()

    def test_every_pair(self):
        old = {
            (r["key"], float(r["high"]), float(r["low"])): (
                r["pg_both"],
                r["growth_both"],
            )
            for r in read("common_levels/any_pair.csv")
            if self.cohort[r["key"]]["gap"] != "material"
        }
        new = {
            (r["key"], float(r["high_uM"]), float(r["low_uM"])): (
                r["particle"],
                str(int(r["growth"] == CLEAR)),
            )
            for r in local("sensitivity.csv")
            if r["view"] == "profile" and r["direct"] == "1"
        }
        self.assertTrue(old)
        self.assertEqual(old, new)
        for r in local("windows.csv"):
            if r["decision"] == "Too little data" and r["active_sources"] != "0":
                for view in ("direct", "particle", "agree"):
                    self.assertEqual(r["any_within_max_" + view], "0")

    def test_gap_totals(self):
        gaps = local("gaps.csv")
        self.assertEqual(
            {r["key"] for r in gaps},
            {k for k, r in self.cohort.items() if r["result"] == "Too little data"},
        )
        self.assertEqual(len(gaps), {"copd": 361, "osteo": 168, "alz": 183}[STUDY])
        for r in local("minimum.csv"):
            computed = minimum(self.data[r["view"], r["key"]], self.refs[r["key"]])
            self.assertEqual(r["joint"], str(computed["joint"]))
            if r["view"] == "profile" and r["high_failed"] == "1":
                self.assertEqual(r["some"], "1")
                self.assertIn(r["joint"], ("2", BLOCKED))
        self.assertEqual(len(local("methods.csv")), 33)
        self.assertFalse(any(int(r["one_for_gene"]) for r in local("methods.csv")))

    def test_two_fresh_levels_per_comparison(self):
        rows = table()
        check_joint(rows, local("cross_project.csv"))
        self.assertEqual(len(rows), {"copd": 27, "osteo": 12, "alz": 25}[STUDY])
        for r in rows:
            k = r["key"]
            pair = (float(r["high_uM"]), float(r["low_uM"]))
            for mode in ("profile", "wells"):
                d = self.data[mode, k]
                for amount in pair:
                    self.assertTrue(unique_level(amount, d))
                for row in self.refs[k]:
                    a, b = float(row["free_min_uM"]), float(row["free_max_uM"])
                    self.assertTrue(compatible(pair, d, a / 2, b))


if __name__ == "__main__":
    unittest.main()
