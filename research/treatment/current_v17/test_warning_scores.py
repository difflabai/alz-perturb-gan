"""Verify family bootstrap, controls, recorded selections and rendered counts."""

import unittest
from xml.etree import ElementTree as ET

import numpy as np
import pandas as pd

import warning_chart as ch
import warning_eval as ev
import warning_fit as wf
import warning_model as m
import warning_sources as ws


class TestScores(unittest.TestCase):
    def test_whole_family_draws(self):
        families = np.array(["a", "a", "b", "c", "c", "d", "e"])
        y = np.array([1, 0, 0, 0, 1, 0, 1])
        g = np.array([0, 0, 0, 0, 0, 1, 1])
        i, j = m.pairs(g, families, y)
        x = np.arange(len(y), dtype=float)
        score = np.stack((x, y, -x, np.zeros_like(x)), 1)
        u = ev.orientation(score, i, j)
        out = ev.bootstrap(families, i, j, u, draws=213)
        names, codes = np.unique(families, return_inverse=True)
        r = np.random.default_rng(m.SEED).multinomial(
            len(names), np.full(len(names), 1 / len(names)), 213
        )
        indices = np.arange(len(y))
        expected = []
        for a in r:
            ix = np.repeat(indices, a[codes])
            b, c = m.pairs(g[ix], families[ix], y[ix])
            if len(b):
                expected.append(ev.orientation(score[ix], b, c).mean(0))
        np.testing.assert_allclose(out, expected)
        np.testing.assert_array_equal(out[:, 1], 1)
        np.testing.assert_array_equal(out[:, 3], 0.5)

    def test_five_choices_per_group_including_ties(self):
        t = pd.DataFrame({"fold": np.tile(np.arange(4), 10)})
        z = ev.top(t, np.zeros((40, 3)), 5)
        self.assertTrue(z[:20].all())
        self.assertFalse(z[20:].any())

    def test_missing_counts_and_product_identity(self):
        t = ws.frozen()
        self.assertTrue((t["low"].notna() == (t.n_low >= 2)).all())
        self.assertTrue((t["high"].notna() == (t.n_high >= 2)).all())
        self.assertTrue(t.sample_id.dropna().is_unique)
        self.assertTrue(t.jump.dropna().is_unique)
        self.assertFalse(t.loc[t.connectivity_only.notna(), "image"].any())
        a = ws.table(ws.IN / "wells.csv.gz")
        self.assertFalse(a.duplicated(["key", "step", "plate"]).any())
        self.assertTrue((t.groupby("family").fold.nunique() == 1).all())

    def test_held_fit_and_choices(self):
        t, q = wf.frozen()
        self.assertEqual(len(q), len(t) * 3)
        self.assertEqual(len(m.NAMES), 33)
        for k in range(ws.SPLITS):
            held = set(t.key[t.fold == k])
            avoid = set(t.family[t.fold == k])
            previous = set()
            for f in m.FRACTIONS:
                run = wf.open_fit(k, f)
                used = set(run["training"])
                self.assertTrue(previous < used)
                self.assertEqual(held, set(run["test"]))
                self.assertTrue(used.isdisjoint(held))
                self.assertTrue(set(t.family[t.key.isin(used)]).isdisjoint(avoid))
                self.assertEqual([v["seed"] for v in run["runs"]], list(m.SEEDS))
                self.assertTrue(
                    all(
                        v["status"] == "completed" and v["steps"][-1]["step"] == 1200
                        for v in run["runs"]
                    )
                )
                previous = used
        v = ws.table("summary.csv")
        a = ws.table("outcomes.csv")
        self.assertEqual(len(a), len(t))
        self.assertTrue(a.flag.equals(ev.outcome(t).flag))
        self.assertEqual(len(v), 3 * len(m.NAMES))
        self.assertTrue((v.found + v.missed == a.flag.sum()).all())
        self.assertTrue((v.choices == 20).all())
        self.assertEqual(v.correct.between(0, 1).sum(), len(v))

    def test_warning_chart_and_round(self):
        t = ws.table("outcomes.csv")
        r = ws.table(wf.ROUND / "outcomes.csv")
        y = t.set_index("id").flag
        self.assertEqual(set(y.index), set(r.id))
        np.testing.assert_array_equal(y.loc[r.id], r.outcome.eq("pass"))
        ch.run(True)
        root = ET.fromstring(ch.PATH.read_bytes())
        chart = root.findall("{http://www.w3.org/2000/svg}rect")[1:]
        self.assertEqual(len(chart), 100)
        for i, (_, value) in enumerate(ch.counts()[2]):
            self.assertEqual(
                sum(v.get("fill") == "#AB460C" for v in chart[i * 20 : (i + 1) * 20]),
                value,
            )


if __name__ == "__main__":
    unittest.main()
