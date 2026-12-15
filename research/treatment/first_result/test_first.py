import itertools
import unittest

import first
from first import audit


class TestDecisions(unittest.TestCase):
    def test_all_combinations(self):
        readings = [
            {"outcome": k, "growth": g}
            for k, g in itertools.product(
                ["pass", "fail", "unknown"], ["clear", "warning", "unknown"]
            )
        ]
        for high, low in itertools.product([None, *readings], repeat=2):
            for lower in (True, False):
                call, saved = first.route(high, low, lower)
                self.assertEqual(call, audit.decide(high, low))
                if saved:
                    self.assertIsNotNone(high)
                    self.assertIsNotNone(low)
                    self.assertEqual((low if lower else high)["outcome"], "fail")
                    self.assertEqual(call, audit.RNA)

    def test_boundary_may_change_high(self):
        a, b = [{"dose": d, "outcome": "fail", "growth": "clear"} for d in (1, 1.5)]
        w = audit.windows([a, b])
        self.assertEqual(first.partial(first.span(w, 1, 1.49)), "fixed miss")
        self.assertEqual(first.partial(first.span(w, 1, 1.5)), "higher level changes")
        self.assertEqual(first.partial(first.span(w, 0.99, 1)), "different coverage")

    def test_bounds_are_attained(self):
        sets = [{"a", "b", "c"}, {"b", "c", "d"}, {"e", "f", "g"}]
        unknown = {"a", "b", "d", "g"}
        for x, y in itertools.product(sets, repeat=2):
            outcomes = []
            for bits in itertools.product((0, 1), repeat=len(unknown)):
                passing = {k for k, v in zip(sorted(unknown), bits, strict=True) if v}
                outcomes.append(len(passing & x) - len(passing & y))
            self.assertEqual(
                (min(outcomes), max(outcomes)), first.difference(x, y, unknown)
            )

    def test_ties_and_nonfinite(self):
        self.assertTrue(first.ordering(0.1, 0.1))
        self.assertFalse(first.ordering(0.05, -0.05))
        with self.assertRaises(ValueError):
            first.ordering(float("nan"), 0)

    def test_replay(self):
        first.verify()
        rows = first.index(audit.read(first.OLD / "current.csv"))
        data = first.profiles()
        items, partials, variants = first.replay(rows, data)
        self.assertEqual(
            {t["key"] for t in items},
            {k for k, r in rows.items() if r["result"] == first.MISS},
        )
        self.assertEqual(
            {t["key"] for t in partials},
            {k for k, r in rows.items() if r["gap"] in {"single", "close"}},
        )
        for r in variants:
            self.assertEqual(r["result"], r["profile_result"])
            if r["result"] in {audit.PASS, audit.WARN}:
                self.assertEqual(r["lower_saved"] + r["higher_saved"], 0)
        for p in first.schedule(rows, data, first.index(partials)):
            self.assertEqual(p["needed"], 1 + int(bool(p["if_gene_target_met_uM"])))
            self.assertEqual(rows[p["key"]]["result"], first.UNKNOWN)

    def test_predictions(self):
        rows = first.index(audit.read(first.OLD / "current.csv"))
        pairs, _, _ = first.replay(rows, first.profiles())
        picks, ranking = first.ranking()
        self.assertEqual(len(picks), 33)
        methods, choices, _ = first.predictions(pairs, ranking)
        self.assertTrue(
            all(0.01 <= r["lower_uM"] < r["higher_uM"] <= 5 for r in choices)
        )
        baseline = sum(r["lower_saved"] for r in choices)
        for c in methods:
            if c["status"] == "ok":
                self.assertEqual(
                    c["second_saved"], baseline + c["more_saved"] - c["fewer_saved"]
                )
                self.assertLessEqual(c["second_saved"], c["pairs"])
            else:
                self.assertEqual(c["second_saved"], "")
