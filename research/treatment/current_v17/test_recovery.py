"""Tests for fixed outcome slots, source alignment and uncertainty."""

import itertools
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pandas as pd

import recovery as a
import recovery_pairs as p
from recovery_links import linked


class Interval(unittest.TestCase):
    def test_precision(self):
        self.assertAlmostEqual(
            a.arm_half(NS(center="1.2", low="0.96", high="1.5")), 0.30
        )
        for lo, hi in [("0.0", "2.0"), ("2.0", "0.0"), ("1.2", "1.3")]:
            self.assertTrue(np.isnan(a.arm_half(NS(center="1.2", low=lo, high=hi))))

    def test_covariance(self):
        lo, mid, hi = a.normal_errors(3, 4) / a.Z
        np.testing.assert_allclose([lo, mid, hi], [1, 5, 7])
        for rho in np.linspace(-1, 1, 11):
            self.assertLessEqual(lo, np.sqrt(25 - 24 * rho))
            self.assertGreaterEqual(hi, np.sqrt(25 - 24 * rho))
        for x in [0, -1, np.nan]:
            with self.assertRaises(ValueError):
                a.normal_errors(x, 4)

    def test_unmatched(self):
        self.assertIn(
            "Unmatched",
            a.interval(
                NS(interval=np.nan, active_minus_control=1, arm_difference=np.nan), {}
            )[-1],
        )
        x = NS(
            interval=np.nan,
            active_minus_control=1,
            arm_difference=1,
            trial="a",
            unit="events",
        )
        self.assertIn("count", a.interval(x, {})[-1])
        x.trial = "NCT03345407"
        self.assertIn("Posterior", a.interval(x, {})[-1])

    def test_denominator(self):
        row = NS(interval_n_active=12, interval_n_control=20, active_n=10, control_n=20)
        with self.assertRaises(ValueError):
            a.crude(row)
        row.active_n = 12
        row.sample = "table"
        row.arm_counts = np.nan
        row.interval = "Newcombe"
        row.unit = "events"
        row.active_value = 13
        row.control_value = 1
        with self.assertRaises(ValueError):
            a.crude(row)
        row.unit = "people"
        with self.assertRaises(ValueError):
            a.crude(row)

    def test_no_positive_at_zero(self):
        self.assertEqual(a.classify(np.nan, 1), "unknown")
        self.assertEqual(a.classify(-1, 0), "spans zero")
        self.assertEqual(a.classify(0, 1), "spans zero")
        with self.assertRaises(ValueError):
            a.classify(1, -1)

    def test_saved_data(self):
        x = a.analyze()
        self.assertEqual(len(x), a.N)
        self.assertTrue(x.loc[x.interval.eq(""), "excluded"].ne("").all())
        t = x.loc[x.interval.ne("")]
        self.assertTrue((t.low.le(t.effect) & t.high.ge(t.effect)).all())
        self.assertTrue((t.same_threshold.dropna().eq(True)).all())
        self.assertTrue((t.same_sign.dropna().eq(True)).all())
        self.assertEqual(set(x.loc[x.status == "unknown", "agrees"].dropna()), set())


class Pair(unittest.TestCase):
    def test_one_chance_only(self):
        self.assertEqual(p.both("pass", "unknown"), "unknown")
        self.assertEqual(p.both("fail", "unknown"), "fail")
        self.assertEqual(p.both("pass", "pass"), "pass")
        self.assertEqual(p.big("unknown", "no"), "unknown")
        with self.assertRaises(ValueError):
            p.both("pass", "")

    def test_sorting(self):
        v = pd.DataFrame(
            {
                "trial": ["c", "b", "a", "y", "z"],
                "parent": ["A"] * 3 + ["unresolved"] * 2,
                "enrolled": [10, 10, 10, 11, 9],
                "outcome": ["pass", "unknown", "fail", "fail", "fail"],
                "selected": [False, False, True, True, True],
            }
        )
        t = p.studies(v)
        self.assertEqual(t[t.sequence.eq(2)].trial.tolist(), ["b"])
        self.assertEqual(t[t.sequence.eq(1)].trial.tolist(), ["y", "a", "z"])
        for bad in [
            v.assign(enrolled=np.nan),
            v.assign(selected=True),
            v.assign(trial="a"),
        ]:
            with self.assertRaises(ValueError):
                p.studies(bad)

    def test_adverse_unknowns(self):
        x = np.array([1, -1, 0, 1, -1])
        y = np.array([True, False, False, False, False])
        u = np.array([False, True, True, True, False])
        b = np.ones((5, 5), int)
        r = p.compare(x, y, u, b)
        bounds = [x @ y + x[u] @ v for v in itertools.product([0, 1], repeat=3)]
        self.assertEqual([r["minimum"], r["maximum"]], [min(bounds), max(bounds)])
        with self.assertRaises(ValueError):
            p.compare(x, y, y, b)

    def test_transitive(self):
        w, k, c = p.weights([{"a"}, {"b"}, {"a", "b"}, set(), set()], 50)
        self.assertEqual(k, 3)
        self.assertTrue(np.all(w[:, 0] == w[:, 1]))
        np.testing.assert_array_equal(w[:, 0], w[:, 2])
        self.assertNotEqual(c[3], c[4])
        self.assertEqual(
            p.rank_accuracy(
                np.array([1, 1, 0]),
                np.array([1, 0, 0], bool),
                np.array([0, 0, 1], bool),
                c[:3],
            )[0],
            0,
        )

    def test_lookups(self):
        self.assertEqual(
            linked(
                ["NCT00000001", "nct00000002", "NCT00000003"],
                "NCT00000001",
                {"NCT00000001", "NCT00000002"},
            ),
            "NCT00000002",
        )
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "x"
            a.save(f, {"n": 2}, False)
            with self.assertRaises(ValueError):
                a.save(f, {"n": 3}, True)

    def test_missing_is_not_failure(self):
        m = a.read(a.P / "pairs.csv")
        x = m[~m.second_present]
        self.assertTrue(x["repeat"].eq(p.OPEN).all())
        self.assertTrue(x.observed_pair.eq(p.OPEN).all())
        self.assertTrue(x.repeat_safety_gap.isna().all())
        self.assertTrue(m.loc[m.known_test_after_gap, "reported"].eq(p.OPEN).all())
        self.assertTrue(m.loc[m.two_passes.eq(p.YES), "second_present"].all())

    def test_replay(self):
        a.run(True)
        p.run(True)
        summary = json.loads((a.P / "summary.json").read_text())
        self.assertEqual(summary["studies"], a.N)
        self.assertEqual(summary["all_filters"], 0)
        if a.D == "copd":
            t = a.read(a.P / "pairs.csv")
            self.assertEqual(sum(t.repeat_without_late_analysis == p.YES), 0)
