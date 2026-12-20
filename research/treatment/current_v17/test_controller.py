"""Verify that proposal choices and feature preparation cannot see held labels."""

import unittest
from unittest.mock import patch
from xml.etree import ElementTree as ET

import numpy as np
import pandas as pd

import controller_chart as draw
import controller_eval as e
import controller_fit as c
from test_warning_model import synthetic


class TestControllers(unittest.TestCase):
    def test_train_ranks(self):
        np.testing.assert_array_equal(c.pct([4, 1, 1, -1]), [0.875, 0.5, 0.5, 0.125])
        for y in [[np.nan], [], [1, np.inf]]:
            with self.assertRaises(ValueError):
                c.pct(y)
        g = np.array([0, 1, 1, 1, 1, 0])
        fam = np.array([3, 4, 4, 5, 6, 7])
        y = np.array([1, 3, 4, 3, 2, 0.5])
        i, j = c.ordered(g, fam, y)
        self.assertEqual(
            set(zip(i, j, strict=True)), {(0, 5), (1, 4), (2, 3), (2, 4), (3, 4)}
        )
        np.testing.assert_allclose(
            c.m.quality(np.column_stack((y, -y, y * 0)), (i, j)), [1, 0, 0.5]
        )

    def test_isolated_transforms(self):
        s, labels = synthetic()
        tr, te = s.split(0, 0.25)
        y = np.linspace(-1, 2, len(labels))
        y[te] = np.nan
        with patch.object(s, "raw", wraps=s.raw) as own:
            x, z = c.data(s, tr, y[tr], te)
            self.assertEqual(len(own.call_args_list), 4)
            for event in own.call_args_list:
                pool, percentile, rows = event.args
                self.assertFalse(set(pool) & set(te))
                self.assertFalse(set(s.family[rows]) & set(s.family[pool]))
                np.testing.assert_array_equal(c.pct(y[pool]), percentile)
            self.assertEqual(z.shape, (len(te), 16))
            self.assertTrue(np.isfinite(z).all() and np.isfinite(x).all())
        with self.assertRaises(ValueError):
            c.data(s, tr, y, te)
        with self.assertRaises(ValueError):
            c.data(s, tr, y[tr], tr[:1])
        u, v = c.data(s, tr, 10 * y[tr] + 5, te)
        np.testing.assert_array_equal(u, x)
        np.testing.assert_array_equal(v, z)

    def test_only_strict_improvement(self):
        for q in [0, 0.5, 0.59, 0.6]:
            self.assertEqual(c.choose("old", 0.60, "new", q), "old")
        self.assertEqual(c.choose("old", 0.60, "new", 0.61), "new")
        with self.assertRaises(ValueError):
            c.choose("old", 0.6, "new", np.nan)
        raw = np.zeros((24, 16))
        raw[0, 0] = 2.0
        sample = c.banks(22, raw, {"steps": [{"raw": raw.tolist()}]})
        self.assertEqual(set(sample), set(c.STRATEGIES))
        self.assertEqual(sample[c.PG][0, 0], 1)
        for w in sample.values():
            self.assertEqual(w.shape, (24, 16))
        with self.assertRaises(ValueError):
            c.banks(22, raw, {"steps": [{"raw": raw[1:].tolist()}]})

    def test_artificial_isolation(self):
        self.assertEqual(c.TRUTH.shape, (16,))
        self.assertEqual(np.linalg.norm(c.TRUTH), 1)
        items = ["fraction", "known", c.OLD, c.MAIN, c.name(c.TOY, c.PG)]
        self.assertEqual(c.rules(pd.DataFrame(columns=items)), [c.OLD, c.MAIN])
        self.assertEqual(c.rules(pd.DataFrame(columns=items), True), items[-1:])

    def test_limits_preserve_training_selection(self):
        t = c.s.table(c.ROOT / "limits.csv")
        self.assertEqual(len(t), 144)
        self.assertTrue((t.upper >= t.selected).all())
        self.assertTrue((t.with_start >= t.retained).all())
        self.assertTrue((t.starting.eq(t.retained) | t.selected.eq(t.retained)).all())
        self.assertTrue(t.improved.between(0, 24).all())
        z = e.weighted(t)
        pd.testing.assert_frame_equal(
            z, c.s.table(c.ROOT / "diagnosis.csv"), check_exact=True
        )

    def test_outcomes_and_figure_match(self):
        import json

        picks = json.loads((c.ROUND / "picks.json").read_text())
        v = c.s.table(c.ROUND / "outcomes.csv").set_index("id", verify_integrity=True)
        q = c.s.table(c.ROOT / "summary.csv")
        full = q[q.fraction.eq(1)].set_index("rule")
        self.assertEqual(set(picks), set(full.index))
        for k, items in picks.items():
            self.assertEqual(len(set(items)), c.N)
            self.assertEqual(v.loc[items].outcome.eq("pass").sum(), full.at[k, "found"])
            self.assertNotIn(c.TOY, k)
        self.assertTrue(full.draws.gt(9900).all())
        n, alerts, rows = draw.counts()
        self.assertEqual(n, len(v))
        self.assertEqual(alerts, v.outcome.eq("pass").sum())
        tree = ET.fromstring(draw.PATH.read_bytes())
        rect = [k for k in tree.iter() if k.tag.endswith("}rect")][1:]
        self.assertEqual(len(rect), c.N * len(rows))
        for row, (_, found) in enumerate(rows):
            self.assertEqual(
                sum(
                    r.get("fill") != "#CCDCD9"
                    for r in rect[c.N * row : c.N * (row + 1)]
                ),
                found,
            )
        draw.run(True)
