"""Regression tests for the retrospective combination check."""

import unittest
from unittest.mock import patch

import numpy as np

from iteration_scope import local_imports, require_local

with local_imports():
    import preference_group_eval as c
require_local(c)
g = c.g
v = c.v
a = v.a
s = a.s


class Combination(unittest.TestCase):
    def test_ties(self):
        with patch.object(g, "K", 2):
            (r, f), picked = g.place([0, 2, 0, -1])
            self.assertEqual(picked, [1, 0])
            np.testing.assert_array_equal(r, [2.5, 1, 2.5, 4])
            np.testing.assert_array_equal(f, [0.5, 1, 0.5, 0])
            self.assertEqual(f.sum(), 2)
            with self.assertRaises(ValueError):
                g.place([1, np.inf])
            with self.assertRaises(ValueError):
                g.place([0])

    def test_votes(self):
        v = np.array([[2, 1, 3, 3], [0.25, 0.24, 0.25, 0.25]])
        np.testing.assert_array_equal(g.combine(v, True), [2, 0, 1, 1])
        np.testing.assert_array_equal(g.combine(v, False), [-2, -1, -3, -3])

    def test_training_priority(self):
        def row(a, b, i):
            return {"proposal": i, "agreement": a, "margin": b}

        data = [
            row(0.8, 1, 2),
            row(0.4, 5, 1),
            row(0.8, 1, 3),
            row(0.8, 0.99, 4),
            row(0.8 + 1e-14, 1, 5),
        ]
        self.assertEqual(
            [r["proposal"] for r in sorted(data, key=g.sort_key)], [2, 3, 5, 4, 1]
        )

    def test_rebuild(self):
        g.freeze(True)
        out = g.locked()
        controls = {g.key(k) for k in out}
        for q in s.read(a.P / "runs.csv"):
            if q["scope"] == "synthetic":
                continue
            for rule in g.OPTIONS:
                for i, n in enumerate(a.h.STEPS):
                    key = (q["scope"], q["method"] + "_" + rule, q["seed"], str(n))
                    self.assertEqual(key in controls, i < int(q["checkpoints"]))
                    required = all((*key[:2], x, key[3]) in controls for x in g.SEEDS)
                    self.assertEqual((*key[:2], "both", key[3]) in controls, required)

    def test_all_opportunities_counted(self):
        offered = s.read(a.P / "opportunities.csv")
        p = list(
            filter(
                lambda r: g.key(r) == g.key(offered[0]), s.read(a.P / "proposals.csv")
            )
        )
        x = a.f.make_blocks(s.locked()[0])[a.D]
        used = {
            (*g.key(q), q["proposal"]): q["parents"]
            for q in offered
            if g.key(q) == g.key(p[0])
        }
        self.assertEqual(g.bank(p, x, used).shape, (24, 2, len(x[0])))
        self.assertFalse(used)
        with self.assertRaises(ValueError):
            g.bank(p[:-1], x, used)
        with self.assertRaises(ValueError):
            g.bank(p, x, {(*g.key(q), q["proposal"]): "wrong" for q in p})

    def test_compare(self):
        tables = c.evaluate(True)
        comparisons = tables["group_comparisons"]
        for row in tables["group_decisions"]:
            if row["status"] == "incomplete":
                self.assertEqual(row["qualifies"], "")
                continue
            self.assertEqual(
                row["qualifies"], row["controls_beaten"] == 30 and row["two_seeds_gain"]
            )
        actual = [
            r
            for r in comparisons
            if r["read"] == "updated"
            and r["scope"] == "original"
            and r["method"] == "controller_rank"
        ]
        self.assertEqual(len(actual), 60)
        self.assertEqual(len({(r["reference"], r["fractional"]) for r in actual}), 60)
        self.assertTrue(
            {
                "winner",
                "best_generated",
                "untrained",
                "pooled_local",
                "pooled_random",
                "pooled_examples",
                "enrolled",
            }
            <= {r["reference"] for r in actual}
        )


if __name__ == "__main__":
    unittest.main()
