"""Guard evidence levels, exact identities, hidden outcomes and paired statistics."""

import json
import sys
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import display
from freeze import rankings, verify
from history import historic, verify_history
from judge import diff, precision
from plates import KEY, scenario
from study import (
    ALL,
    BASE,
    EXTRA,
    HERE,
    HI,
    MODES,
    ROOT,
    SEEDS,
    STUDY,
    panel,
    pools,
    read,
    roster,
)


class Borrow(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.scores = verify()
        cls.picks = rankings(cls.scores)
        cls.out = read(HERE / "outcomes.csv").set_index("key")
        cls.hist, cls.other = verify_history()
        cls.b = read(HERE / "history_drugs.csv").set_index("key")

    def test_splits(self):
        t = roster()
        self.assertFalse(set(t.family) & set(historic().family))
        self.assertTrue(t.groupby("family").fold.nunique().eq(1).all())
        self.assertTrue(t.outcome.isna().equals(t.fold.lt(0)))
        self.assertTrue(
            t.key[t.fold.lt(0)].reset_index(drop=True).equals(self.scores.key)
        )
        self.assertTrue(read(HERE / "history_features.csv").outcome.isna().all())
        for n in [25, 50, 75, 100]:
            q = panel(n)
            self.assertEqual(set(q.fold), {-1, 0, 1, 2, 3, 4})
            self.assertEqual(set(q[q.fold.lt(0)].key), set(self.scores.key))

    def test_missing(self):
        p = read(HERE / "profiles.csv").set_index("key")
        x = read(HERE / "by_id.csv")
        self.assertTrue(
            (x.loc[x.usable, "genes"] * 10 >= 9 * x.loc[x.usable, "total"]).all()
        )
        self.assertTrue(x.CID.is_unique)
        self.assertTrue(p.used.gt(0).equals(p.direct.notna()))
        self.assertTrue(
            (
                x.groupby("key").usable.sum().reindex(p.index, fill_value=0) == p.used
            ).all()
        )
        f = read(HERE / "features_100.csv.gz")
        v = f[~f.available]
        for k in ["THP-1 transfer", "THP-1 measured", "THP-1 reconstruction"]:
            np.testing.assert_array_equal(v[k], v.center)

    def test_order(self):
        self.assertEqual(len(self.picks[ALL]), 95)
        for pool, orders in self.picks.items():
            keys = pools()[pool.split(" • ")[0]]
            for v in orders.values():
                self.assertEqual(len(set(v)), 10)
                self.assertTrue(set(v) <= keys)
                if pool.endswith("profiles"):
                    self.assertTrue(self.out.loc[v, "used"].gt(0).all())

    def test_original(self):
        for source, index, pick in [
            (self.out, "signal", self.picks[ALL]),
            (self.b, "hit", self.other["all"]),
        ]:
            for keys in pick.values():
                self.assertEqual(len(keys), 10)
                self.assertTrue(source.loc[keys, index].isin([0, 1]).all())
        v = []
        for k in [ALL, HI]:
            for m in [BASE, EXTRA]:
                small = self.out.loc[self.picks[k][m]]
                v.append(int(small["signal" if k == ALL else "high_repeat"].sum()))
        v.extend(
            int(self.b.loc[self.other["all"][m], "hit"].sum()) for m in [BASE, EXTRA]
        )
        self.assertEqual(v, display.counts())

    def test_ties(self):
        y = np.array([0, 1, 1, 0])
        self.assertAlmostEqual(precision(y, np.ones(4)), 0.5)
        self.assertAlmostEqual(
            precision(y, np.array([4, 2, 3, 1])), (1 / 2 + 2 / 3) / 2
        )
        self.assertTrue(np.isnan(precision(0 * y, y)))

    def test_missing_bounds(self):
        x = list(range(10))
        y = list(range(2, 12))
        z = diff(x, y, {0: 1, 1: 1, 10: 0}, {k: k for k in x + y}, False)
        self.assertEqual((z["shared"], z["minimum"], z["maximum"]), (8, 1, 2))
        self.assertEqual(diff(x, x, {}, {}, False)["maximum"], 0)

    def test_family_test(self):
        x = list(range(10))
        y = list(range(2, 12))
        labs = {i: int(i < 2) for i in range(12)}
        f = {k: k for k in labs}
        self.assertEqual(diff(x, y, labs, f, True)["p"], 0.5)
        f[1] = 0
        self.assertEqual(diff(x, y, labs, f, True)["p"], 1.0)

    def test_versions(self):
        for mode in MODES:
            for seed in SEEDS:
                a = json.loads((HERE / f"{mode}_{seed}.json").read_text())
                self.assertEqual((a["recipe"], a["release"]), ("unified_v17", "0.18.1"))
                self.assertEqual(a["attempts"][-1]["result"], "finished")
                v = read(HERE / f"{mode}_{seed}_draws.csv.gz")
                self.assertEqual(len(v[v.method.eq("ParticleGAN")]), 24)

    def test_reliance(self):
        a = read(HERE / "scramble.csv")
        self.assertEqual(len(a), 1001)
        self.assertEqual(a.iloc[0].listed, display.counts()[1])
        self.assertEqual(a.iloc[0].history, display.counts()[5])
        self.assertEqual(
            [int((a[k].iloc[1:] >= a[k].iloc[0]).sum()) for k in ("listed", "history")],
            [0, 28] if STUDY == "osteo" else [1000, 1000],
        )

    def test_exposure(self):
        v = scenario()
        self.assertTrue(v.estimate_uM.between(0.048, 0.058).all())
        t = read(HERE / "entinostat.csv")
        self.assertTrue(t.key.eq(KEY).all())
        self.assertEqual(t[t.upper_estimate].above.sum(), 0)
        self.assertEqual(
            t[t.upper_estimate].plates.sum(), {"copd": 10, "osteo": 5, "alz": 9}[STUDY]
        )
        if STUDY == "copd":
            r = read(HERE / "rociletinib.csv")
            self.assertEqual(
                (r[r.within].plates.sum(), r[r.within].above.sum()), (6, 0)
            )

    def test_graph(self):
        doc = ET.fromstring(display.svg())
        self.assertEqual(len(doc.findall(".//{*}circle")), 60)
        self.assertEqual(
            display.svg(), (ROOT.parents[1] / "docs/borrow-cells.svg").read_text()
        )
        self.assertEqual(
            (ROOT.parents[1] / "docs/borrow-cells.csv").read_bytes(),
            (HERE / "outcomes.csv").read_bytes(),
        )
        self.assertIn('id="borrow-cells"', display.section("x"))
        self.assertEqual(display.note("no such record"), "")
        self.assertEqual(
            (ROOT.parents[1] / "RESEARCH.md").read_text().count("]](#other-screens)"), 0
        )


if __name__ == "__main__":
    unittest.main()
