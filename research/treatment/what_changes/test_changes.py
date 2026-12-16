"""Exhaustive small examples and invariants covering the saved comparisons."""

import itertools
import math
import unittest
import xml.etree.ElementTree as ET

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

import change_chart as chart
import focus
import limits
import ranking
import replay as lab
import settle


def powerset(d):
    return [set(u) for n in range(len(d) + 1) for u in itertools.combinations(d, n)]


class Changes(unittest.TestCase):
    def test_ceiling_selection(self):
        for levels in powerset([0.125, 0.24, 0.25, 0.5, 0.75, 1, 2, 10]):
            table = list(lab.select_intervals(levels))
            for c in {0, math.inf, *levels, *[math.nextafter(v, 0) for v in levels]}:
                h = max((d for d in levels if d <= c), default=0)
                l = max((d for d in levels if d <= h / 2), default=0)
                if math.isinf(c):
                    c = 25
                wanted = [(h, l)] if l else []
                self.assertEqual(
                    [(a, b) for a, b, end in table if a <= c < end], wanted
                )
        with self.assertRaises(ValueError):
            list(lab.select_intervals([0, 10]))

    def test_closed_study_half_open_interval(self):
        self.assertTrue(lab.overlaps(0.1, 0.2, 0.05, 0.1))
        self.assertTrue(lab.overlaps(0.1, 0.2, 0.1, 0.1))
        self.assertFalse(lab.overlaps(0.1, 0.2, 0.2, 0.2))

    def test_exclusions(self):
        for v in chart.GAPS.values():
            if v["gap"] == "material":
                self.assertFalse(any(int(v["exclude_" + s]) for s in lab.CYCLES))
                continue
            if v["exclude_primary"] == "1":
                self.assertGreater(int(v["profile_pairs"]), 0)
                self.assertIn(v["profile_rule_direct"], lab.FAILED)
            if v["exclude_consistent"] == "1":
                for k in (
                    "primary",
                    "particle",
                    "individual",
                    "independent",
                    "repeated",
                    "no_reuse",
                    "any_pair",
                ):
                    self.assertEqual(v["exclude_" + k], "1")
        self.assertTrue(chart.STRONG <= chart.EXCLUDED)
        self.assertEqual(chart.OPEN & chart.IN_LISTS, set())

    def test_possible(self):
        found = lab.local("possible.csv")
        for r in found:
            if r["result"] == lab.GAP:
                self.assertEqual(r["positive_active"], "")
                self.assertEqual(r["wells_same_rule"], "True")
                self.assertGreater(float(r["factor_from_upper"]), 1)
                self.assertEqual(r["at_two_levels_direct"], "False")
            if r["share_anchor"] == "1":
                self.assertTrue(r["high_anchor"])
                self.assertEqual(r["high_anchor"], r["low_anchor"])

    def test_difference(self):
        a = {"A", "B", "C"}
        b = {"A", "D", "E"}
        for pool in powerset(a | b):
            actual = [len(a & w) - len(b & w) for w in powerset(pool)]
            self.assertEqual(limits.bounds(a, b, pool), (min(actual), max(actual)))
            for l, r in ((a, b), (b, a)):
                t = limits.tally(len((l - r) & pool), len((r - l) & pool))
                costs = []
                for known in powerset(pool):
                    for won in powerset(known):
                        if (
                            min(
                                len(l & (won | x)) - len(r & (won | x))
                                for x in powerset(pool - known)
                            )
                            > 0
                        ):
                            costs.append(len(known))
                self.assertEqual(min(costs, default=""), t["min_results_left_ahead"])

    def test_complete_coverage(self):
        bag = {k: {"name": k, "gene_readings": "2" if k == "a" else ""} for k in "abcd"}
        pairs = focus.contrasts(
            {
                "A": set("ax"),
                "B": set("bx"),
                "C": set("ca"),
                "D": set("ad"),
                "E": set("cd"),
            },
            set(bag),
        )
        for pool in powerset(set(bag)):
            for r in settle.cover(pairs, pool, bag, limit=4):
                self.assertEqual(
                    r["comparisons_covered"],
                    max(
                        sum(bool(l | h) and (l | h) <= v for _, _, l, h in pairs)
                        for v in powerset(pool)
                        if len(v) <= r["allow_up_to"]
                    ),
                )
        for r in focus.front(bag, "all", pairs, {k: k for k in bag}, "all", "all"):
            n = r["medicines"]
            possible = [s for s in powerset(set(bag)) if len(s) == n]
            counts = [sum(bool(s & (a | b)) for _, _, a, b in pairs) for s in possible]
            self.assertEqual(r["touches"], max(counts))
            self.assertEqual(r["sets_tied_for_reach"], counts.count(max(counts)))

    def test_budgets(self):
        pairs = lab.local("differences.csv.gz")
        plans = lab.local("panels.csv")
        for r in plans:
            if r["methods"] != "all lists" or r["scope"] != "all incomplete":
                continue
            selected = set(filter(None, r["selected"].split("|")))
            diff = [
                set(filter(None, (u["left_only"] + "|" + u["right_only"]).split("|")))
                for u in pairs
            ]
            self.assertEqual(sum(bool(z & selected) for z in diff), int(r["touches"]))
            self.assertEqual(
                sum(bool(z) and z <= selected for z in diff), int(r["covers_all_open"])
            )
        self.assertEqual(int(chart.EVERY["covers_all_open"]), 0)
        self.assertEqual(chart.NEXT["without_growth_plan"], "1")
        self.assertEqual(
            chart.FIRST["all_touched"],
            max((r["all_touched"] for r in chart.PLANS), key=int),
        )

    def test_rank_feasibility(self):
        rng = np.random.default_rng(408)
        for n in range(1, 6):
            for _ in range(40):
                a, b, c, d, e = (set(rng.choice(8, n, replace=False)) for _ in range(5))
                gap = max(
                    min(len(a & s), len(b & s)) - max(len(x & s) for x in [c, d, e])
                    for s in powerset(set(range(8)))
                )
                for margin in [1, 2]:
                    self.assertEqual(
                        ranking.feasible(a, b, [c, d, e], margin), gap >= margin
                    )

    def test_metrics_are_tie_aware(self):
        rng = np.random.default_rng(23)
        v = np.array([1.0, 2.0, 2.0, 3.0, 4.0, 4.0])
        labels = np.array([0, 1, 0, 1, 0, 1])
        w = rng.integers(0, 4, (35, len(v)))
        w[0] = [1, 0, 1, 0, 1, 0]
        m = ranking.weighted_metrics(v, labels, w)
        for i, counts in enumerate(w):
            real = np.repeat(labels, counts)
            scores = np.repeat(v, counts)
            if len(set(real)) == 2:
                self.assertAlmostEqual(
                    m["average_precision"][i], average_precision_score(real, scores)
                )
                self.assertAlmostEqual(m["concordance"][i], roc_auc_score(real, scores))
            else:
                self.assertTrue(np.isnan(m["concordance"][i]))
                if real.sum() == 0:
                    self.assertTrue(np.isnan(m["average_precision"][i]))

    def test_identical_lists(self):
        ten = lab.lists()
        for m in lab.RANKINGS:
            self.assertTrue(any(ten[m] == ten[t] for t in ranking.controls(ten)))
        curves = lab.local("curve.csv")
        self.assertEqual(
            [int(r["budget"]) for r in curves], list(range(1, len(curves) + 1))
        )
        self.assertEqual(curves[9]["could_both_gain_two"], "0")
        for r in curves:
            self.assertLessEqual(int(r["both_margin"]), 0)
            if int(r["could_both_gain_two"]):
                self.assertGreaterEqual(
                    min(int(r["first_upper"]), int(r["repeat_upper"])), 2
                )

    def test_report(self):
        ET.fromstring(chart.chart())
        self.assertEqual(sum(n for t, n, c in chart.legend()), len(chart.GAPS))
        for k in chart.GAPS:
            self.assertEqual(bool(chart.note(k)), k not in chart.HOLD)
        self.assertIn('id="missing-tests"', chart.section("https://example.org"))
