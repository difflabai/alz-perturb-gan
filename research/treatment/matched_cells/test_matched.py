"""Guard against assigning extra evidence to duplicates or changing the held cohort."""

import json
import unittest

import numpy as np
import pandas as pd

from evaluate import family_draws, paired
from features import aggregate, target
from fit import FINAL, K, correlations, inputs, normalize, picks, smaller
from fixed import (
    FEATURES,
    GROUP,
    HERE,
    LEVEL,
    LINE,
    ROOT,
    ROUND,
    frame,
    read,
    stamp,
    universe,
)
from pairs import choices, counts, lock


class Rules(unittest.TestCase):
    def test_exact_pairs(self):
        abc = set("ABC")
        s = {1.25: abc, 0.625: abc, 0.624: abc, 0.32: set("DEF"), 0.2: set("ABD")}
        self.assertEqual(lock(choices(s)), {"high": 1.25, "low": 0.625, "lines": 3})
        self.assertEqual(lock(choices(s, 1.249))["lines"], 0)
        self.assertEqual(lock(choices(s, target={1.25, 0.624}))["low"], 0.624)
        self.assertEqual(choices(s, target={0.625, 0.32}), [])
        self.assertEqual(choices(s, 0), [])
        self.assertEqual(choices(s, np.nan), [])
        self.assertEqual(counts(choices(s, desired=(0.625, 1.24))), 0)
        self.assertEqual(counts(choices(s, desired=(0.625, 1.24), tolerance=1.25)), 3)
        self.assertEqual(choices({1.251: abc, 0.624: abc}), [])

    def test_three_shared_lines(self):
        s = {1: set("ABC"), 0.45: set("ABD"), 0.2: set("ACD")}
        self.assertEqual(counts(choices(s)), 2)
        self.assertEqual(lock(choices(s))["lines"], 0)
        s[0.12] = set("ABCDE")
        self.assertEqual(lock(choices(s))["low"], 0.12)
        self.assertFalse(choices({1: set("ABC"), 0.5: set("DEF")}))

    def test_weaker_of_four(self):
        x = pd.DataFrame(
            [
                {
                    "key": "x",
                    "purpose": "benchmark",
                    "low": 0.2,
                    "high": 0.5,
                    "pert_dose": d,
                    "scope": "all",
                    "line": l,
                    "plates": 2,
                    "first_direct": a,
                    "later_direct": b,
                    "first_separate": 0.2,
                    "later_separate": 0.3,
                }
                for l in ["X", "Y", "Z"]
                for d, a, b in [(0.2, 0.3, 0.1), (0.5, 0.2, -0.1 if l == "X" else 0.4)]
            ]
        )
        z = aggregate(x).iloc[0]
        self.assertEqual(z.n, 3)
        self.assertEqual(z.Median, 0.1)
        self.assertAlmostEqual(z.Mean, 0.1 / 3)
        self.assertAlmostEqual(z.Generated, 0.2)
        self.assertAlmostEqual(z["Share positive"], 2 / 3)
        for v in [
            pd.concat([x, x.iloc[:1]]),
            x.iloc[1:],
            x.assign(line=LINE),
            x.assign(plates=1),
        ]:
            with self.assertRaises(ValueError):
                aggregate(v)

    def test_splits_and_inputs(self):
        u = universe()
        g = frame(HERE / "cohort.csv")
        self.assertEqual(set(u.key), set(g.key))
        self.assertFalse(set(g[g.fold.lt(0)].family) & set(g[g.fold.ge(0)].family))
        self.assertTrue(g.loc[g.status.eq("entered"), "lines"].ge(3).all())
        self.assertTrue(
            g[g.blood_lines.gt(0)].blood_high.le(g[g.blood_lines.gt(0)].free_peak).all()
        )
        self.assertTrue(g[g.status.eq("entered")].fold.ge(-1).all())
        for file, digest in json.loads((HERE / "inputs.json").read_text()).items():
            self.assertEqual(digest, stamp(ROOT / file))
        for fold, dev in [(-1, True), (2, False)]:
            with self.assertRaises(ValueError):
                target(g[g.fold.eq(fold)], dev)

    def test_no_leakage(self):
        p = read(HERE / "plates.csv.gz")
        source = p[p.source & ~p.blocked]
        self.assertNotIn(LINE, set(source.line))
        if LINE == "NPC":
            self.assertNotIn("NEU", set(source.line))
        self.assertFalse(set(p[p.line.eq(LINE)].rna_plate) & set(source.rna_plate))
        self.assertTrue(p.groupby(GROUP).blocked.nunique().eq(1).all())
        self.assertFalse(p.duplicated(GROUP + ["rna_plate"]).any())
        x = np.array([[3.0, 1.0], [1.0, 1.0], [1000000.0, 2.0]])
        z, mu, sd = normalize(x, np.array([True, True, False]))
        np.testing.assert_allclose(mu, [2.0, 1.0])
        np.testing.assert_allclose(sd, [1.0, 1.0])
        np.testing.assert_allclose(z[0], [1.0, 0.0])

    def test_drug_ties_and_order(self):
        t = pd.DataFrame({"key": list("ABCDEFGHIJKL"), "a": 1, "b": np.arange(12)})
        self.assertEqual(picks(t)["a"], list("ABCDEFGHIJ"))
        self.assertEqual(picks(t)["b"], list("LKJIHGFEDC"))
        with self.assertRaises(ValueError):
            picks(t.iloc[::-1])
        with self.assertRaises(ValueError):
            picks(t.iloc[:9])
        np.testing.assert_allclose(
            correlations(t[["a", "b"]].to_numpy(), t.b.to_numpy()), [0, 1]
        )

    def test_whole_families(self):
        families = np.array(["X", "Y", "X", "Z", "Y"])
        for v in family_draws(families, 45):
            self.assertEqual(sum(v == 0), sum(v == 2))
            self.assertEqual(sum(v == 1), sum(v == 4))
            self.assertTrue((np.diff(v) >= 0).all())
        x = np.arange(20)
        s = pd.DataFrame({"a": x, "b": -x})
        y, r = paired([x], s, np.column_stack([x > 9, x / K]), x)
        np.testing.assert_allclose(y[0], [[10, 14.5], [0, 4.5]])
        np.testing.assert_allclose(r[0], [1, -1])


class Reproduction(unittest.TestCase):
    def test_source_coverage(self):
        p = read(HERE / "plates.csv.gz")
        t = frame(HERE / "used_plates.csv.gz")
        keys = [*GROUP, "rna_plate", "project_code", "detections", "wells"]
        v = t.merge(
            p[keys + ["source", "blocked"]], on=keys, how="left", validate="1:1"
        )
        self.assertTrue(v.source.eq(True).all())
        self.assertTrue(v.blocked.eq(False).all())
        m = json.loads((HERE / "matrix.json").read_text())
        self.assertEqual(m["rows"], int(t.detections.sum()))
        self.assertEqual(m["genes"], 978)
        z = frame(HERE / "lines.csv.gz")
        self.assertTrue(z.plates.ge(2).all())
        self.assertNotIn(LINE, set(z.line))

    def test_holdouts_and_controls(self):
        f = inputs()
        self.assertTrue(f.label.notna().equals(f.fold.ge(0)))
        for p in (25, 50, 75, 100):
            keep = smaller(f, p)
            self.assertFalse((keep & f.fold.lt(0)).any())
            self.assertFalse(set(f[keep].family) & set(f[~keep].family))
        x = frame(HERE / "predictions.csv.gz")
        self.assertEqual(
            picks(x[f.fold.eq(-1)]), json.loads((ROUND / "picks.json").read_text())
        )
        w = frame(HERE / "weights.csv").set_index("method")[FEATURES]
        for name in FINAL:
            seed = name.split()[-1]
            self.assertTrue(w.loc[f"Remove new {seed}"].iloc[10:].eq(0).all())
            self.assertTrue(w.loc[f"Measured {seed}"].iloc[[6, 8, 14]].eq(0).all())
            self.assertAlmostEqual(w.loc[name].sum(), w.loc[f"Measured {seed}"].sum())
        t = frame(HERE / "results.csv")
        self.assertTrue(t.places.eq(10).all())
        self.assertTrue(t.drugs.eq(f.fold.eq(-1).sum()).all())
        self.assertTrue(t.both_clear.le(t.pass_in_range).all())

    def test_independent_plate_check(self):
        y = frame(HERE / "outcomes.csv")
        drugs = set(y.key)
        plates = frame("individual_wells/plates.csv.gz")
        p = plates[plates.key.isin(drugs)]
        for label in ["low", "high"]:
            t = y[["key", label]].rename(columns={label: "pert_dose"})
            rep = p.merge(t, on=LEVEL).sort_values([*LEVEL, "rank"])
            f = rep.drop_duplicates(LEVEL).set_index("key").loc[y.key]
            np.testing.assert_allclose(
                y[label + "_first"], f.direct, rtol=0, atol=2e-14
            )
            np.testing.assert_allclose(
                y[label + "_first_pg"], f.separate, rtol=0, atol=2e-14
            )
            self.assertTrue(rep.groupby(LEVEL).size().ge(2).all())
        self.assertTrue(y.groupby("key").size().eq(1).all())
        c = frame("individual_wells/cutoffs.csv").set_index("view").cutoff
        cols = ["low_first", "high_first", "low_later_direct", "high_later_direct"]
        actual = y[cols].gt(c.direct).all(axis=1)
        self.assertTrue(actual.equals(y.pass_direct))
        self.assertTrue(
            y.both_clear.equals(actual & y.growth.eq("clear") & y.high.le(y.free_peak))
        )
        close = read(ROUND / "outcomes.csv")
        self.assertTrue(close.outcome.eq("pass").equals(actual))

    def test_growth_pairs(self):
        from growth_audit import distinct

        def sample(d):
            return {
                "screen": "PRISM",
                "dose": d,
                "n_ptc": 100,
                "ptc": 90,
                "lung_ptc": 90,
            }

        self.assertEqual(distinct([sample(0.625)], 0.37, 1.11)[-1], "no match")
        self.assertEqual(
            distinct([sample(0.625), sample(0.25)], 0.37, 1.11)[-1], "at least 80%"
        )
        self.assertEqual(
            distinct([sample(0.625), sample(0.25)], 0.37, 1.26)[-1], "no match"
        )
        self.assertEqual(
            distinct([sample(0.625), dict(sample(0.25), ptc=79.9)], 0.37, 1.11)[-1],
            "below 80%",
        )

    def test_distinct_sources(self):
        t = frame(HERE / "outcomes.csv").set_index("key")
        g = frame(HERE / "growth.csv.gz")
        w = frame(HERE / "warnings.csv.gz")
        self.assertTrue(g.groupby("key").size().eq(5).all())
        enough = g[g.distinct_decision.eq("at least 80%")]
        self.assertTrue(enough.distinct_low.lt(enough.distinct_high).all())
        for side in ["low", "high"]:
            ratio = enough["distinct_" + side] / enough[side + "_uM"]
            self.assertTrue(ratio.between(0.5, 2).all())
        self.assertFalse((t.same_reading & t.growth.eq("clear")).any())
        self.assertEqual(set(t[t.extra_clear].index), set(enough.key) - set(w.key))
        self.assertTrue(t.screen_consistent.equals(t.pass_in_range & t.extra_clear))
        self.assertFalse(set(t[t.screen_consistent].index) & set(w.key))


if __name__ == "__main__":
    unittest.main()
