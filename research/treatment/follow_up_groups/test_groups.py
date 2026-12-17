import unittest

import pandas as pd

from baseline import HERE, KEY, STUDY, recode
from effects import assess
from followup import flags


class TestGroups(unittest.TestCase):
    def test_visit_definitions(self):
        raw = pd.DataFrame(
            {
                "PANEL": [21, 21, 21, 21],
                "DUPERSID": ["A", "A", "B", "C"],
                "ICD10CDX": ["J44", "J42", "J47", "I10"],
                "CCSR1X": ["RSP008", "RSP008", "RSP008", "CIR007"],
            }
        )
        c = flags(raw.assign(IPNUM=[1, 2, 2, 1], ERNUM=[0, 1, 0, 2]), 2016)
        b = flags(raw.assign(IPCOND=[1, 1, 1, 1], ERCOND=[2, 1, 2, 1]), 2024)
        pd.testing.assert_frame_equal(c, b)
        self.assertEqual(len(c), 3)
        self.assertEqual(
            (c.admitted.sum(), c.urgent.sum(), c.broad_admission.sum()), (1, 1, 2)
        )
        d = flags(
            raw.assign(
                IPNUM=[0, 0, 0, 0],
                ERNUM=[2, 0, 0, 0],
                ICD9CODX=["496", "491", "494", "401"],
                CCCODEX=["127", "127", "127", "98"],
            ),
            2009,
        )
        self.assertEqual((d.admitted.sum(), d.urgent.sum()), (0, 1))
        with self.assertRaises(ValueError):
            flags(raw.assign(IPCOND=0, ERCOND=1), 2023)

    def test_membership(self):
        z = pd.DataFrame(
            {
                "PANEL": [15] * 3,
                "DUPERSID": ["A", "B", "C"],
                "drug": ["a", "b", "c"],
                "uses_test": [1] * 3,
            }
        )
        sub = recode(z, "a", ["b"], ["test"])
        self.assertNotIn("uses_test", sub)
        self.assertEqual(sub["first"].tolist(), [1, 0])
        with self.assertRaises(ValueError):
            recode(pd.concat([z, z]), "a", ["b"], [])

    def test_guard(self):
        group = {
            "first": "x",
            "second": "group",
            "kind": "group",
            "decision": "comparable",
            "difference": -3,
            "p": 0.012,
            "low": -5,
            "high": -1,
        }
        other = {
            "first": "x",
            "second": "one",
            "kind": "largest",
            "difference": -2,
            "decision": "comparable",
            "p": 0.15,
        }
        excluded = {
            "first": "x",
            "second": "none",
            "kind": "single",
            "decision": "few outcomes",
        }
        detail = [
            {
                "first": "x",
                "second": "group",
                "check": "late",
                "decision": "few outcomes",
            }
        ]
        a, _ = assess([group, other, excluded], detail)
        self.assertAlmostEqual(a.iloc[0].holm, 0.036)
        self.assertEqual(a.follow.sum(), 0)

    def test_table(self):
        a = pd.read_csv(HERE / "results.csv")
        b = pd.read_csv(HERE / "checks.csv")
        g = pd.read_csv(HERE / "groups.csv")
        self.assertEqual(
            g[["first", "second"]].values.tolist(),
            a[["first", "second"]].values.tolist(),
        )
        for f in [a, b]:
            self.assertFalse(set(f) & set(KEY))
            for r in f.itertuples():
                if r.decision != "comparable":
                    self.assertTrue(pd.isna(getattr(r, "difference", None)))
                    continue
                for side in ["first", "second"]:
                    n = int(getattr(r, side + "_n"))
                    events = getattr(r, side + "_events")
                    self.assertGreaterEqual(min(events, n - events), 10)
                self.assertLess(r.low, r.difference)
                self.assertGreater(r.high, r.difference)
                self.assertAlmostEqual(
                    r.first_pct - r.second_pct, r.difference, places=4
                )
        for root in a[a.kind.eq("group")].itertuples():
            names = {
                r.removeprefix("omit ")
                for r in b.loc[
                    (b["first"] == root.first) & b["check"].str.startswith("omit "),
                    "check",
                ]
            }
            self.assertEqual(set(root.medicines.split("|")), names)
        if STUDY == "alz":
            prev = pd.read_csv(HERE.parent / "daily_function/results.csv")
            prev = prev.loc[
                (prev["first"] == "celecoxib") & (prev["second"] == "naproxen")
            ].iloc[0]
            current = a[a["second"] == "naproxen"].iloc[0]
            self.assertEqual(
                (current.first_events, current.second_events),
                (prev.first_events, prev.second_events),
            )


if __name__ == "__main__":
    unittest.main()
