"""Check exam inclusion, direction, missing observations and independence of the surveys."""

import unittest
from unittest.mock import patch

import pandas as pd

from iteration_scope import local_imports, require_local

with local_imports():
    import blood_pressure_nhanes as n
require_local(n)
h = n.h


class Exams(unittest.TestCase):
    def test_exposure(self):
        items = [
            (1, "losartan", 180),
            (2, "losartan", 366),
            (2, "valsartan", 20),
            (3, "lisinopril", 400),
            (3, "hydrochlorothiazide and losartan", 200),
            (4, "amlodipine", 380),
            (4, "metolazone", 10),
            (5, "losartan", 179),
            (6, "lisinopril", 214),
            (6, "metoprolol", 200),
            (7, "chlorthalidone", 600),
            (7, "indapamide", 240),
            (8, "losartan", 200),
            (9, "amlodipine", 366),
            (10, "valsartan", 366),
            (10, "amlodipine-atorvastatin", 1),
        ]
        demo = pd.DataFrame({"SEQN": range(1, 11)}).assign(
            cycle="A", DIQ010=2, BPQ020=1, BPQ080=1, MCQ160A=1, RIAGENDR=2, OSQ060=1
        )
        demo.loc[demo.SEQN == 9, "BPQ020"] = 2
        rx = pd.DataFrame(items, columns=["SEQN", "drug", "RXDDAYS"]).assign(cycle="A")
        v = n.roster(demo, rx).set_index("SEQN")
        self.assertEqual(set(v.index), {1, 6, 8})
        self.assertEqual(v.at[6, "uses_beta"], 1.0)
        self.assertEqual(v.at[8, "drug"], "losartan")
        with self.assertRaises(ValueError):
            n.roster(demo, pd.concat([rx, rx]))

    def test_reverse(self):
        rows = [
            {
                "first": a,
                "second": b,
                "primary": (a, b) == h.PRIMARY,
                "decision": "few users",
            }
            for a, b in h.PAIRS
        ]
        rows[0].update(
            decision="comparable",
            p=0.002,
            difference=0.5,
            low=0.01,
            high=0.99,
            stable=True,
        )
        measured = pd.DataFrame(n.direction(rows))
        self.assertEqual(measured.point.iloc[0], h.PAIRS[0][0])
        self.assertEqual(h.observed(rows[0]), h.PAIRS[0][1])
        self.assertEqual(measured.supported.iloc[0], h.PAIRS[0][0])
        self.assertAlmostEqual(measured.holm.iloc[0], 0.03)
        self.assertEqual(measured.point.iloc[1], "unknown")
        for extra in ({"p": 0.01}, {"low": -0.1}, {"stable": False}):
            self.assertEqual(
                next(n.direction([{**rows[0], **extra}, *rows[1:]]))["supported"],
                "unknown",
            )
        with self.assertRaises(ValueError):
            list(n.direction(rows[:-1]))
        choices = pd.DataFrame(
            [
                {
                    "level": 1000,
                    "tag": "named",
                    "survey": True,
                    "profile": p,
                    "first": a,
                    "second": b,
                    "method": "balanced",
                    "pick": a,
                }
                for p in n.r.PROFILES
                for a, b in h.PAIRS
            ]
        )
        paired = measured.copy()
        paired.at[0, "point"] = h.PAIRS[0][1]
        compared = list(n.compare(measured, paired, choices))
        self.assertEqual(compared[0]["between"], "opposes")
        self.assertEqual(compared[0]["generated_vs_exam"], "agrees")
        self.assertEqual(compared[0]["generated_vs_follow_up"], "opposes")
        self.assertEqual(compared[-1]["between"], "unavailable")
        with self.assertRaises(ValueError):
            list(n.compare(measured, paired, choices.iloc[1:]))
        with self.assertRaises(ValueError):
            list(n.compare(measured, paired.iloc[::-1], choices))

    def test_missing(self):
        x, y = h.PRIMARY
        v = pd.DataFrame({"drug": [x] * 50 + [y] * 50})
        row, checks = n.examine(v.iloc[1:], None, x, y)
        self.assertEqual(row["decision"], "few users")
        self.assertFalse(checks)

        def main(z):
            return {"decision": "comparable", "difference": z, "second_measure": 1.0}

        for missing, values, expected in [
            (-1, [main(0.5)] * 4, False),
            (0.5, [main(0.5)] * 4, True),
            (0.5, [main(0.5)] * 3 + [main(-1)], False),
            (0.5, [main(0.5)] * 3 + [{"decision": "few exams"}], False),
        ]:
            with (
                patch.object(n.ex, "check", side_effect=values),
                patch.object(
                    n.ex,
                    "missing_exam",
                    return_value={"missing_low": missing, "missing_high": 1},
                ),
            ):
                result, checks = n.examine(v, None, x, y)
                self.assertEqual(result["stable"], expected)
                self.assertEqual(len(checks), 4)

    @unittest.skipUnless(n.LOCK.exists(), "Survey comparison pending")
    def test_locked(self):
        t = n.frozen()
        self.assertEqual(len(t["exam_agreement"]), 15)
        self.assertEqual(len(t["exams"]), 15)
        self.assertEqual(len(t["exam_coverage"]), 6)
        self.assertTrue(all(not set(x) & set(n.select.KEYS) for x in t.values()))


if __name__ == "__main__":
    unittest.main()
