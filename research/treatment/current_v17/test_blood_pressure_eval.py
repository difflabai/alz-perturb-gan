"""Synthetic end-to-end coverage of the frozen model and survey comparison."""

import unittest

import pandas as pd

from iteration_scope import local_imports, require_local

with local_imports():
    import blood_pressure_eval as e
require_local(e)
h, r = e.h, e.r


class Results(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        v = h.panel.expand(h.read(h.P / "molecules.csv"))
        # Main model and tissue controls always disagree on the primary comparison.
        cols = {}
        score = (
            v.drug.map(
                {k: i for i, k in enumerate(sorted(h.panel.IDS.values()))}
            ).astype(float)
            / 12
        )
        for profile in r.PROFILES:
            for k in r.METHODS:
                s = score.copy()
                s.loc[v.drug.eq(h.panel.PRIOR)] = 1 if profile != "generated" else -1
                if k == "positive":
                    s.loc[v.tag.eq("neutral")] = 0.0
                cols[profile + "_" + k] = s
        ranks = r.ranked(v.assign(**cols))
        pairs = pd.DataFrame(r.calls(ranks))
        cls.pred = {
            "scores": ranks,
            "calls": pairs,
            "stability": pd.DataFrame(r.agreement(pairs)),
        }
        data = []
        for first, second in r.PAIRS:
            main = (first, second) == h.PRIMARY
            good = first == "lisinopril"
            record = {
                "first": first,
                "second": second,
                "primary": main,
                "users": second,
                "decision": "few outcomes",
                "point": "unknown",
                "supported": "unknown",
                "stable": False,
            }
            if main:
                d = -0.5 if good else 0.5
                record.update(
                    decision="comparable",
                    point="lisinopril",
                    supported="lisinopril",
                    difference=d,
                    holm=0.03,
                    low=d - 0.1,
                    high=d + 0.1,
                    stable=True,
                )
            data.append(record)
        cls.data = pd.DataFrame(data)

    def test_comparison(self):
        a, b = h.PRIMARY
        for x, y, s in [
            (a, b, "opposes"),
            (a, a, "agrees"),
            ("unknown", a, "unavailable"),
            (b, "unknown", "unavailable"),
            ("tie", "tie", "survey tie"),
            ("tie", b, "model tie"),
        ]:
            self.assertEqual(e.compare((a, b), x, y), s)
        with self.assertRaises(ValueError):
            e.compare((a, b), "unknown", "invalid")

    def test_complete(self):
        results, decision = e.grade(self.pred, {"results": self.data})
        self.assertEqual(decision["survey_comparable"], 1)
        self.assertEqual(decision["survey_supported"], 1)
        self.assertTrue(decision["beats_prior_and_tissues"])
        self.assertEqual(decision["survey_stable"], 15)
        self.assertEqual(decision["choice"], "lisinopril")
        self.assertEqual(decision["assessment"], "agrees")
        g = results["accuracy"]
        self.assertEqual(len(g), 18 * len(r.METHODS))
        self.assertTrue(g.point_unavailable.eq(14).all())
        q = results["changes"]
        self.assertTrue(q.loc[q.method == "positive", "stable"].eq(0).all())
        self.assertTrue(
            q.loc[q.method == "positive", "any_rename"]
            .eq(q.loc[q.method == "positive", "pairs"])
            .all()
        )
        self.assertEqual(len(results["controls"]), 16)

    def test_incomplete(self):
        p = self.pred["calls"]
        p = p[p.survey].reset_index(drop=True)
        with self.assertRaises(ValueError):
            e.merge(p.iloc[1:], self.data)
        with self.assertRaises(ValueError):
            e.merge(pd.concat([p, p.iloc[:1]]), self.data)
        with self.assertRaises(ValueError):
            e.merge(p, self.data.iloc[:-1])
        with self.assertRaises(ValueError):
            e.merge(p, self.data.assign(stable=False))
        with self.assertRaises(ValueError):
            e.merge(p, self.data.assign(difference=0))
        with self.assertRaises(ValueError):
            e.merge(p.assign(pick="tie"), self.data)
        with self.assertRaises(ValueError):
            e.merge(p.assign(primary=True), self.data)

    def test_missing(self):
        data = self.data.assign(
            decision="few outcomes", point="unknown", supported="unknown", stable=False
        ).drop(columns=["difference", "low", "high", "holm"])
        out, decision = e.grade(self.pred, {"results": data})
        self.assertEqual(decision["survey_comparable"], 0)
        self.assertEqual(decision["survey_supported"], 0)
        self.assertEqual(decision["assessment"], "unavailable")
        self.assertFalse(decision["beats_prior_and_tissues"])
        self.assertTrue(out["accuracy"].point_agrees.eq(0).all())
        self.assertTrue(out["accuracy"].supported_unavailable.eq(15).all())

    @unittest.skipUnless(
        (e.P / "evaluation.json").exists(), "Survey comparison pending"
    )
    def test_report(self):
        e.run(True)
        g = h.read(h.P / "compared.csv")
        self.assertEqual(len(g), 15 * len(r.PROFILES) * len(r.METHODS) * 6)


if __name__ == "__main__":
    unittest.main()
