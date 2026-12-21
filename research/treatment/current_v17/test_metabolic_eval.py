"""Missing safety records and tie-breaking must not improve the results."""

import unittest
from types import SimpleNamespace

import numpy as np
import pandas as pd

from iteration_scope import local_imports

with local_imports():
    import metabolic_eval as m
    from metabolic_eval import data, rank


class EventTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.trials, cls.panel, _ = m.prep.frozen()

    def test_missing(self):
        r = SimpleNamespace(
            trial="a",
            active="A",
            control="B",
            enrolled=100,
            drug="c",
            parent="p",
            group="g",
            previous=False,
        )
        e = {"eventGroups": [{"id": "A"}, {"id": "B"}], "seriousEvents": []}
        self.assertEqual(data.record(e, r, m.PRIMARY)["status"], "absent")
        stat = {"groupId": "A", "numAffected": 0, "numAtRisk": 50}
        e["seriousEvents"] = [{"term": m.PRIMARY, "stats": [stat]}]
        self.assertEqual(data.record(e, r, m.PRIMARY)["status"], "incomplete")
        e["seriousEvents"][0]["stats"].append(dict(stat, groupId="B"))
        z = data.record(e, r, m.PRIMARY)
        self.assertEqual(z["status"], "complete")
        self.assertEqual(m.one(pd.DataFrame([z]))["grade"], "unknown")
        e["seriousEvents"].append(e["seriousEvents"][0])
        with self.assertRaises(ValueError):
            data.record(e, r, m.PRIMARY)

    def test_events(self):
        s = []
        for r in self.trials.itertuples():
            for k in data.TERMS:
                t = {
                    "term": k,
                    "trial": r.trial,
                    "group": r.group,
                    "drug": r.drug,
                    "previous": r.previous,
                    "status": "complete",
                    "a": 0,
                    "n": 100,
                    "b": 12,
                    "m": 100,
                }
                if r.drug == "empagliflozin" and k == m.OTHER:
                    t.update(a=9, b=1)
                if r.drug == "alogliptin":
                    t.update(status="absent", a="", b="", m="", n="")
                s.append(t)
        q = pd.DataFrame(s)
        all_, drop, tests = m.combine(q)
        self.assertEqual(len(tests), 54)
        self.assertEqual(len(all_), 108)
        d = m.decisions(all_, drop, tests).set_index("name")
        self.assertEqual(d.loc["alogliptin", "grade"], m.UNKNOWN)
        self.assertEqual(d.loc["dapagliflozin", "grade"], m.PASS)
        self.assertTrue(d.loc["dapagliflozin", "remains"])
        self.assertEqual(d.loc["empagliflozin", "grade"], m.PASS)
        self.assertFalse(d.loc["empagliflozin", "remains"])
        answers = m.percentages(q)
        self.assertTrue(
            answers.loc[answers.drug.eq("alogliptin"), "direction"].isna().all()
        )
        x = self.panel.assign(
            **{method: np.zeros(len(self.panel)) for method in rank.SIGNAL}
        )
        t, n = rank.ranking(x)
        for k in rank.MAIN:
            self.assertTrue(rank.picks(t, k))
        for k in rank.MAIN:
            self.assertTrue(n[n.panel.eq(k) & n.primary].boundary_tie.item())
        a = m.details(t, d.rename_axis("name").reset_index())
        b = m.comparison(a)
        self.assertTrue(
            (b.tie_min <= b.confirmed).all() and (b.confirmed <= b.tie_max).all()
        )
        self.assertTrue((b.confirmed + b.unknown + b.failed).eq(rank.K).all())
        self.assertTrue((b.gain_min <= b.gain).all() and (b.gain <= b.gain_max).all())
        self.assertFalse(b.advances.any())

    def test_overlap(self):
        b = pd.DataFrame(
            {
                "parent": list("abcde"),
                "group": "g",
                "drug": list("pqrst"),
                "generated": [5, 4, 3, 2, 1],
                "measured": [1, 4, 5, 2, 3],
            }
        )
        v = pd.concat(
            [rank.order(b, k, k) for k in ("generated", "measured")], ignore_index=True
        ).assign(panel="target")
        v["outcome"] = v.parent.map(
            {"a": m.PASS, "b": m.UNKNOWN, "c": m.UNKNOWN, "d": m.FAIL, "e": m.UNKNOWN}
        )
        z = m.comparison(v).set_index("method").loc["measured"]
        self.assertEqual(z.overlap, 2)
        self.assertEqual(z.gain, 1)
        self.assertEqual(z.gain_min, 0)
        self.assertEqual(z.gain_max, 1)


if __name__ == "__main__":
    unittest.main()
