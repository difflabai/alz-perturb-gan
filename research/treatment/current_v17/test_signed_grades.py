"""Check cumulative proposal membership, missingness, costs and the public chart."""

import unittest
from xml.etree import ElementTree as ET

import numpy as np

from iteration_scope import local_imports

with local_imports():
    import agreement_eval as g
    import signed_chart as chart
    from agreement_eval import fit, it, se, table


class Outcomes(unittest.TestCase):
    def test_pairing_and_earlier_results(self):
        a = table(fit.P / "orders.csv.gz")
        b = table(g.P / "orders.csv.gz")
        se.previous(a)
        g.previous(b)
        u, summary = se.decision(a)
        v, change = g.compare(b)
        self.assertEqual((len(u), len(v)), (22, 39))
        self.assertFalse(summary["proceed"] or change["proceed"])
        changed = v.loc[v.rule.eq(g.af.RAW)].iloc[0]
        self.assertEqual(change["hits"] - summary["hits"], changed.extra)
        for rows in [u, v]:
            self.assertTrue(
                (rows.worst <= rows.extra).all() and (rows.extra <= rows.best).all()
            )
            self.assertTrue((rows.unknown + rows.failed + rows.hits).eq(20).all())

    def test_cumulative(self):
        x = table(fit.P / "diversity.csv")
        p = table(fit.P / "additional.csv.gz")
        for (k, name), part in x.groupby(["fold", "method"]):
            before = set()
            for row in part.sort_values("round").itertuples(index=False, name=None):
                r = dict(zip(x.columns, row, strict=True))
                a = p[p.fold.eq(k) & p.method.eq(name) & p["round"].eq(r["round"])]
                adds = a.loc[a.proposed]
                self.assertEqual(r["added"], len(adds))
                self.assertEqual(r["added_hits"], int(adds.result.eq("pass").sum()))
                self.assertEqual(r["added_open"], int(adds.result.eq("unknown").sum()))
                self.assertEqual(r["chosen_new"], int(a.chosen.sum()))
                self.assertTrue(before <= set(adds.key))
                before = set(adds.key)
        q = table(fit.P / "progress.csv")
        self.assertEqual((int(q.fits.sum()), int(q.new_fits.sum())), (224, 96))

    def test_extra_slots(self):
        x = table(g.P / "spending.csv")
        self.assertTrue(x.open_slots.add(x.spent).eq(4).all())
        self.assertTrue((x.unknown + x.failed + x.passed).eq(x.spent).all())
        s = table(g.P / "evidence.csv.gz")
        s = s[s.method.eq(it.PG) & s.fraction.eq(1) & ~s.shuffled]
        a = table(fit.P / "additional.csv.gz")
        a = a[a.method.eq(it.PG) & a["round"].eq(4) & a.proposed & ~a.chosen]
        self.assertEqual(set(s.key), set(a.key))
        t = s.merge(a, on=["fold", "key"], validate="1:1")
        self.assertTrue(t.result_x.eq(t.result_y).all())
        self.assertTrue(s.votes.between(1, 192).all())
        self.assertTrue(np.all(s.seeds <= s.votes))

    def test_reading(self):
        self.assertEqual(chart.DEST.read_text(), chart.render())
        ET.fromstring(chart.render())
        _, _, _, rows, added, hits = chart.values()
        txt = (g.HERE / "SIGNED.md").read_text()
        self.assertIn(
            f"| Allow negative weights | {rows[1][1][0]} | {rows[1][1][1]} |", txt
        )
        self.assertIn(f"| 4 | {added} | {hits} |", txt)
