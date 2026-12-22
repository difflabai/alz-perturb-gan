"""Safety checks on the extra, exploratory attempt to recover comparable pairs."""

import unittest

import numpy as np
import pandas as pd

from iteration_scope import local_imports, require_local

with local_imports():
    import blood_pressure_background as a
    import blood_pressure_sensitivity as s
require_local(a, s)
b, h = a.b, a.h


class TestRegimen(unittest.TestCase):
    def test_exact(self):
        self.assertEqual(len(b.CLASS), 63)
        q = b.assign(["losartan / hydrochlorothiazide", "metoprolol"], "losartan")
        self.assertEqual(
            q,
            (
                "losartan / hydrochlorothiazide",
                ("hydrochlorothiazide", "metoprolol"),
                True,
            ),
        )
        q = b.assign(["amlodipine", "lisinopril"], "lisinopril")
        self.assertEqual(q, ("lisinopril", ("amlodipine",), False))

    def test_reject(self):
        for products in [
            ["valsartan"],
            ["losartan - unknown"],
            ["losartan", "irbesartan"],
            ["losartan", "amlodipine/losartan"],
            ["losartan and losartan"],
            ["losartan", "valsartan"],
        ]:
            self.assertIsNone(b.assign(products, "losartan"))

    def test_only_one_contrast(self):
        people = pd.DataFrame(
            {
                "drug": ["losartan", "lisinopril", "losartan", "losartan"],
                "companions": [
                    ("lisinopril",),
                    ("losartan",),
                    ("amlodipine",),
                    ("atenolol",),
                ],
                "combo": [True, True, False, True],
                "id": [1, 1, 2, 3],
            }
        )
        contrast = b.contrast(people, "lisinopril", "losartan", ["id"])
        self.assertEqual(list(contrast.id), [2, 3])
        self.assertEqual(
            b.contrast(people, "lisinopril", "losartan", ["id"], True).id.tolist(), [2]
        )
        with self.assertRaises(ValueError):
            b.contrast(people.assign(id=1), "lisinopril", "losartan", ["id"])

    def test_minimum_on_both_sides(self):
        j = pd.DataFrame(
            {"first": [1] * 6 + [0] * 5, "companions": [()] * 11, "combo": False}
        )
        with0 = pd.concat(
            [j, j.assign(companions=[("amlodipine",)] * 11)], ignore_index=True
        )
        valid = pd.Series(True, index=with0.index)
        valid.iloc[6] = False
        fit = b.shared(with0, valid)
        self.assertEqual(len(fit), 11)
        self.assertEqual(set(fit.companions), {("amlodipine",)})
        self.assertTrue(b.shared(j, j["first"].eq(1)).empty)
        self.assertTrue(b.shared(j, j["first"] < 0).empty)
        with self.assertRaises(ValueError):
            b.shared(j, valid)

    def test_longitudinal(self):
        x = pd.DataFrame(
            {
                "id": [1, 1, 2, 2, 3, 3],
                "panel": [1] * 6,
                "drug": [
                    "lisinopril",
                    "lisinopril",
                    "amlodipine",
                    "valsartan",
                    "hydrochlorothiazide",
                    "hydrochlorothiazide - amlodipine",
                ],
                "RXBEGYRX": [2010, 2012, 2010, -9, 2015, 2016],
                "PCIMPFLG": [0, 1, 0, 0, 1, 1],
            }
        )
        v = b.targets(x, ["panel", "id"], False)
        self.assertEqual(v.id.tolist(), [1, 2, 2])
        self.assertEqual(v.iloc[0].orders, 2)
        self.assertEqual(v.iloc[0].start, 2010)
        self.assertEqual(v.iloc[0].matched, 1)
        self.assertTrue(np.isnan(v.iloc[-1].start))

    def test_exam_days(self):
        x = pd.DataFrame(
            {
                "id": [1, 2, 3, 3, 4],
                "panel": [1] * 5,
                "drug": [
                    "lisinopril",
                    "amlodipine",
                    "valsartan",
                    "valsartan",
                    "losartan - hydrochlorothiazide",
                ],
                "RXDDAYS": [179, 180, 365, 365, 700],
                "RXDCOUNT": [1] * 5,
                "RXQSEEN": [1] * 5,
            }
        )
        v = b.targets(x, ["panel", "id"], True)
        self.assertEqual(v.id.tolist(), [2, 4, 4])
        self.assertTrue(v[v.id == 4].combo.all())

    def test_unavailable(self):
        rows = [
            {"first": f, "second": q, "decision": "few users", "stable": False}
            for f, q in h.PAIRS
        ]
        self.assertTrue(
            all(
                u["point"] == "unknown" and u["holm"] == ""
                for u in a.decide(rows, True)
            )
        )
        rows[0].update(
            decision="comparable",
            stable=True,
            p=0.002,
            difference=0.1,
            low=0.01,
            high=0.2,
        )
        self.assertEqual(next(a.decide(rows, False))["supported"], rows[0]["second"])
        self.assertEqual(next(a.decide(rows, True))["supported"], rows[0]["first"])
        rows[0]["stable"] = False
        self.assertEqual(next(a.decide(rows, True))["supported"], "unknown")
        with self.assertRaises(ValueError):
            list(a.decide(rows[:-1], False))

    def test_check_every_variant(self):
        root = {
            "decision": "comparable",
            "difference": 1.0,
            "second_measure": 1.0,
            "missing_low": 0.1,
            "missing_high": 0.3,
        }
        extra = [
            {"decision": "comparable", "difference": 2.0, "check": mode}
            for mode in (*a.n.MODES[1:], "separate")
        ]
        self.assertTrue(a.variants(root, extra, True)["stable"])
        self.assertFalse(
            a.variants(dict(root, missing_low=-0.1), extra, True)["stable"]
        )
        extra[1]["decision"] = "few exams"
        self.assertEqual(a.variants(root, extra, True)["missing"], 1)
        with self.assertRaises(ValueError):
            a.variants(root, extra[:-1], True)

    def test_holm_suppressed(self):
        q = pd.DataFrame(
            [
                {
                    "first": f,
                    "second": z,
                    "check": m,
                    "p": "",
                    "decision": "unavailable",
                }
                for f, z in h.PAIRS
                for m in h.ALL[1:]
            ]
        )
        self.assertTrue(s.adjust(q).across_all.isna().all())
        q.loc[4, ["p", "decision"]] = ["0.002", "comparable"]
        t = s.adjust(q)
        self.assertAlmostEqual(t.at[4, "available_only"], 0.002)
        self.assertAlmostEqual(t.at[4, "across_all"], 0.002 * len(t))
        with self.assertRaises(ValueError):
            s.adjust(q.iloc[1:])
        with self.assertRaises(ValueError):
            s.adjust(q.assign(p=""))

    @unittest.skipUnless(a.LOCK.exists(), "Complete the public reanalysis first")
    def test_published(self):
        q = a.frozen()
        self.assertEqual(len(q["background"]), 30)
        self.assertEqual(len(q["background_comparison"]), 30)
        self.assertFalse(q["background"].duplicated(["survey", *a.KEY]).any())
        for x in q.values():
            self.assertTrue(
                set(x).isdisjoint({"SEQN", "DUPERSID", "year", "companions"})
            )
        self.assertEqual(
            len(q["background_checks"]), 15 * (len(h.ALL) + len(a.n.MODES))
        )
        self.assertEqual(q["background"].primary.sum(), 2)
        h.publish(h.P / "audit.csv", s.adjust(h.frozen()["checks"]), True)
        for k in s.OUTPUT:
            self.assertNotIn("DUPERSID", h.read(h.P / (k + ".csv")))


if __name__ == "__main__":
    unittest.main()
