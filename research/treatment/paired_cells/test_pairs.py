"""Check the design and recreate the cached comparisons without remote files."""

import json
import unittest

import numpy as np
import pandas as pd

from evaluate import CUTOFF, confusion, interval, run
from register import HERE, ROOT, STUDY, TARGET, highest, match, read

EXPECTED = {
    "copd": (155, 148, 1, 263, 65, 41, 7, 39, 82, 19),
    "osteo": (149, 138, 2, 123, 24, 22, 2, 17, 52, 0),
    "alz": (9, 6, 0, 154, 68, 34, 10, 70, 6, 9),
}


class TestPairs(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plan = read(HERE / "plan.csv")
        cls.lines = read(HERE / "lines.csv.gz")
        cls.links = read(HERE / "matched.csv")
        cls.comparison = read(HERE / "comparison.csv")
        cls.summary = json.loads((HERE / "summary.json").read_text())
        cls.sources = read(HERE / "sources.csv.gz")
        cls.gaps = read(HERE / "missing.csv")
        cls.measured = read(ROOT / "extended/concentrations.csv.gz")
        cls.performance = read(HERE / "performance.csv")

    def test_matching_boundaries(self):
        self.assertIsNone(highest([]))
        self.assertIsNone(highest([2, 1.01]))
        self.assertEqual(highest([2, 1, 0.3]), (2, 1))
        self.assertEqual(match([1.25, 0.8, 0.4], 1, 0.5), (0.8, 0.4))
        self.assertEqual(match([1.25, 0.4], 1, 0.5), (1.25, 0.4))
        self.assertIsNone(match([1.25001, 0.5], 1, 0.5))
        self.assertIsNone(match([1, 0.501], 1, 0.5))
        self.assertIsNone(match([1], 1, 0.5))

    def test_coverage(self):
        k = self.plan
        self.assertTrue(k.key.is_unique)
        self.assertEqual(int(k.new_above_ten.sum()), 0)
        first = self.performance.iloc[0]
        legacy = read(HERE / "legacy.csv")
        self.assertEqual(
            (
                int(k.focus.eq("observed").sum()),
                int(first.drugs),
                int(first.missed),
                len(self.gaps),
                self.summary["any_pair"],
                int(k.focus.eq("planned").sum()),
                self.summary["growth_plans_matched"],
                int(self.gaps.lines_matched.sum()),
                int(
                    self.performance.loc[
                        self.performance.set.eq("earlier model subset"), "drugs"
                    ].iloc[0]
                ),
                len(legacy),
            ),
            EXPECTED[STUDY],
        )
        self.assertLessEqual(
            legacy.groupby("key").dose.nunique().max() if len(legacy) else 0, 1
        )
        self.assertFalse(
            any(
                row["new_pair"]
                for row in json.loads((HERE / "extra.json").read_text())[
                    "sciplex_added"
                ]
            )
        )

    def test_plans_are_fixed(self):
        old = read(ROOT / "bounds/opportunities.csv")
        planned = old[old.alternative_pairs.gt(0)].sort_values("key")
        k = self.plan.loc[self.plan.focus.eq("planned")]
        for col, src in [
            ("key", "key"),
            ("high", "hypothetical_high"),
            ("low", "hypothetical_low"),
        ]:
            np.testing.assert_array_equal(k[col], planned[src])
        f = read(ROOT / "bounds/decisions.csv")
        self.assertEqual(
            set(self.gaps.key),
            set(f.key[f.result.eq("Too little data") & f.peak_min.eq(f.peak_max)]),
        )
        self.assertFalse(self.lines.cell_iname.eq(TARGET).any())
        self.assertFalse(self.sources.cell_iname.eq(TARGET).any())
        self.assertTrue(self.sources.sig_id.is_unique)

    def test_archive_project_exclusion(self):
        s = read(ROOT / "extended/signatures.csv.gz")
        t = self.plan[self.plan.focus == "observed"].set_index("key")
        a = s[s.pert_dose.eq(s.key.map(t.high)) | s.pert_dose.eq(s.key.map(t.low))]
        codes = (
            a.sig_id.str.extract(r"^([^\d._]+)", expand=False)
            .groupby(a.key)
            .apply(set)
            .to_dict()
        )
        out = self.links[self.links.kind.eq("distinct")]
        for r in out.itertuples():
            self.assertEqual(set(r.exclude.split("|")), codes[r.key])
        src = (
            self.sources.groupby(["key", "cell_iname", "pert_dose"])
            .project.apply(set)
            .to_dict()
        )
        for r in out.itertuples():
            for level in (r.high, r.low):
                self.assertTrue(src[(r.key, r.cell_iname, level)] - codes[r.key])

    def test_each_pair(self):
        x = self.lines
        self.assertFalse(x.duplicated(["key", "kind", "cell_iname"]).any())
        self.assertTrue((x.high >= 2 * x.low).all())
        self.assertTrue((x.low > 0).all())
        self.assertTrue((x.high <= x.key.map(self.plan.set_index("key").peak)).all())
        for tag in ("high", "low"):
            near = x[x.kind != "any"]
            v = near[tag] / near.key.map(self.plan.set_index("key")[tag])
            self.assertTrue(v.between(0.8, 1.25).all())
            g = x[tag + "_panel"]
            if STUDY == "copd":
                g = pd.concat([g, x[tag + "_A549"]], axis=1).min(axis=1, skipna=False)
            self.assertTrue(
                x.loc[x[tag + "_growth"] == "clear", tag + "_lines"].ge(100).all()
            )
            np.testing.assert_array_equal(g.ge(0.8), x[tag + "_growth"] == "clear")
        np.testing.assert_array_equal(
            (x.pair_direct > CUTOFF) & (x.growth == "clear"), x.both_direct
        )
        near = x[(x.kind == "near") & (x.focus == "planned")]
        self.assertTrue(near.growth.eq("clear").all())
        self.assertFalse((near.pass_direct | near.pass_separate).any())

    def test_independent_reference(self):
        z = self.measured.set_index(["key", "pert_dose"])
        for k in ["high", "low"]:
            ids = pd.MultiIndex.from_frame(self.comparison[["key", k]])
            actual = z.reindex(ids).score.to_numpy()
            np.testing.assert_allclose(
                actual, self.comparison["direct_" + k + "_actual"], atol=1e-11
            )
        self.assertFalse(self.summary["primary_passed"])
        self.assertFalse(self.summary["planned_review"] or self.summary["broad_review"])
        p = self.performance
        self.assertTrue(
            (p.hits + p.false_alarms + p.missed + p.correct_misses == p.drugs).all()
        )
        self.assertEqual((p.iloc[0].hits, p.iloc[0].false_alarms), (0, 0))
        q = self.comparison.query("kind=='near' and lines>=3")
        self.assertAlmostEqual(
            abs(q.direct_actual - q.direct_expected).mean(), p.iloc[0].mae
        )
        self.assertAlmostEqual(
            abs(q.direct_actual - q.direct_baseline).mean(), p.iloc[0].base_mae
        )
        self.assertEqual(q.cluster.nunique(), p.iloc[0].families)

    def test_error_accounting(self):
        v = np.array([CUTOFF, 1, 1, 0])
        w = np.array([CUTOFF, 0, 1, 1])
        self.assertEqual(set(confusion(v, w).values()), {1})
        np.testing.assert_array_equal(
            interval(np.array([-1.0, 1.0]), ["a", "a"]), [0, 0]
        )

    def test_replay(self):
        run(check=True)


if __name__ == "__main__":
    unittest.main()
