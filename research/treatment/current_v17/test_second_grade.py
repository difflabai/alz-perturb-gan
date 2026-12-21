"""Regression checks for paired grades, ties, and diagnostics."""

import unittest

import numpy as np
import pandas as pd

from iteration_scope import local_imports

with local_imports():
    import second_gene_eval as run
with local_imports():
    import second_gene_checks as check


class Grade(unittest.TestCase):
    def test_shared_gap(self):
        a = pd.DataFrame(
            {
                "parent": list("abc"),
                "drug": list("ABC"),
                "trial": list("xyz"),
                "outcome": ["unknown", "pass", "fail"],
                "picked": [True, True, False],
                "share": [1.0, 1, 0],
            }
        )
        b = a.assign(picked=[True, False, True], share=[1.0, 0, 1])
        diff = run.compare(a, b, np.ones((12, 3), int))
        self.assertEqual((diff["minimum"], diff["maximum"], diff["overlap"]), (1, 1, 1))
        with self.assertRaises(ValueError):
            run.compare(a, b.assign(trial=list("bac")), None)

    def test_must_beat_every_control(self):
        a = pd.DataFrame(
            {
                "method": list("abc"),
                "positive": [5] * 3,
                "negative": [5] * 3,
                "hits": [4, 2, 2],
                "fractional": [4.0, 2.0, 2.0],
                "ap": [1.0, 0.6, 0.5],
            }
        )
        t = pd.DataFrame(
            {"against": list("bc"), "minimum": [2.0, 2.0], "boot_low": [1.0, 1.0]}
        )
        self.assertTrue(run.decision(a, t, "a", ["b", "c"])["proceed"])
        for field, value in [("minimum", 1.0), ("boot_low", 0.0)]:
            b = t.copy()
            b.loc[1, field] = value
            self.assertFalse(run.decision(a, b, "a", ["b", "c"])["proceed"])
        self.assertFalse(
            run.decision(a.assign(positive=4), t, "a", ["b", "c"])["proceed"]
        )
        self.assertFalse(run.decision(a.assign(ap=0.6), t, "a", ["b", "c"])["proceed"])

    def test_replay(self):
        run.run(True)
        check.run(True)
        q = run.read(run.P / "paired.csv")
        self.assertTrue(
            q.minimum.le(q.observed).all() and q.maximum.ge(q.observed).all()
        )
        self.assertEqual(q.required.sum(), 27 if run.D == "alz" else 23)
        t = run.read(run.P / "summary.csv")
        self.assertTrue(t.hits.add(t.miss).add(t.unresolved).eq(t.k).all())
        a = run.read(run.P / "changes.csv")
        self.assertTrue(
            a.loc[
                (a.panel == "daily") & (a.left == "gene") & (a.right == "uncached"),
                "swapped",
            ]
            .eq(0)
            .all()
        )
        self.assertTrue(t.loc[t.panel.eq("primary"), "large"].eq("").all())

    def test_chart_and_accessible_data(self):
        import io
        from xml.etree import ElementTree as ET

        with local_imports():
            import second_gene_chart as view
        self.assertEqual(view.DEST.read_text(), view.render())
        ET.fromstring(view.render())
        self.assertEqual(view.public(), (view.DATA / "display.csv").read_text())
        a = pd.read_csv(io.StringIO(view.public()))
        grades = run.read(run.P / "graded.csv.gz")
        b = grades[
            (grades.panel == "daily") & (grades.method == "balanced_generated")
        ].sort_values("rank")
        self.assertEqual(list(a.Now), list(range(1, len(b) + 1)))
        self.assertEqual(
            list(a.Study.str.extract(r"(NCT[0-9]{8})", expand=False)), b.trial.tolist()
        )
        self.assertEqual(list(a["Trial test"]), [view.RESULTS[g][0] for g in b.outcome])
        _, shown, n, k = view.rows()
        self.assertEqual(len(a), n)
        self.assertTrue(a["Picks per list"].eq(k).all())
        visible = a if n == 4 else a[a[["Now", "Before", "Measured"]].min(axis=1) <= k]
        self.assertEqual(set(visible.Drug), {x[0] for x in shown})
