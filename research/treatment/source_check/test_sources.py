"""Replay source, interval and published coverage claims without relying on full dumps."""

import math
import unittest
from unittest.mock import patch

import reach
import verify_groups

# All three reports use the same code and transcriptions.
EXPECTED = {
    "copd": [
        529,
        3,
        170,
        150,
        97,
        123,
        103,
        69,
        144,
        54,
        158,
        16,
        137,
        39,
        6,
        14,
        8,
        4,
        2,
        47,
        34,
        15,
        31,
    ],
    "osteo": [
        329,
        1,
        161,
        146,
        98,
        122,
        112,
        73,
        16,
        37,
        114,
        18,
        127,
        39,
        4,
        11,
        6,
        3,
        2,
        41,
        11,
        3,
        13,
    ],
    "alz": [
        193,
        2,
        10,
        10,
        5,
        10,
        10,
        5,
        139,
        4,
        38,
        0,
        9,
        1,
        0,
        1,
        1,
        0,
        0,
        8,
        0,
        0,
        0,
    ],
}


def tally(data, key):
    return sum(int(r[key]) for r in data)


class SourceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = reach.load("coverage.csv")
        cls.assessed = [r for r in cls.rows if r["question"] == "completed"]
        cls.gaps = [r for r in cls.rows if r["question"] != "completed"]
        cls.groups = reach.load("checked.csv")
        cls.flags = [r for r in reach.load("summary.csv") if r["flagged"] == "1"]

    def test_accounting(self):
        a = self.assessed
        one = [r for r in self.gaps if r["question"] == "no pair anywhere"]
        self.assertTrue(all(r["readings"] == "1" for r in one))
        up = [r for r in self.gaps if r["question"] == "higher peak might add pair"]
        earlier = reach.earlier()
        counts = [
            len(earlier),
            sum(r["gap"] == "material" for r in earlier.values()),
            len(a),
            *(
                tally(a, f)
                for f in [
                    "at_half",
                    "at_tenth",
                    "two_plates",
                    "plates_at_half",
                    "plates_at_tenth",
                ]
            ),
            len(one),
            sum(r["question"] == "no positive lower estimate" for r in self.gaps),
            len(up),
            sum(float(r["factor_to_pair"]) <= 2 for r in up),
            sum(int(r["source_records"]) > 0 for r in a),
            tally(a, "both_sources"),
            sum(r["pair_other"] == "no pair" for r in a),
            len(self.flags),
            *(
                sum(r["result_in_groups"] == f for r in self.flags)
                for f in [
                    "pair across studies",
                    "no pair in checked studies",
                    "depends on study or binding",
                ]
            ),
            sum(r["tier"] == "group" and bool(r["source_flag"]) for r in self.groups),
            sum(bool(r["first_wells_pair_uM"]) for r in one),
            tally(one, "wells_prior_all"),
            tally(self.gaps, "wells_prior_all"),
        ]
        self.assertEqual(counts, EXPECTED[reach.lab.STUDY])
        self.assertEqual(
            set(reach.entry(self.rows)),
            {k for k, r in earlier.items() if r["gap"] != "material"},
        )

    def test_pair_boundaries(self):
        levels = reach.lab.load()[2]
        for r in self.rows:
            for mode, col in [
                ("profile", "first_pair_uM"),
                ("wells", "first_wells_pair_uM"),
                ("profile", "first_repeated_pair_uM"),
            ]:
                values = levels[mode, r["key"]]
                ordered = sorted(
                    x for x in values if "repeated" not in col or values[x].plates >= 2
                )
                need = next((x for x in ordered if x >= 2 * ordered[0]), None)
                self.assertEqual(need, float(r[col]) if r[col] else None)
                if need is not None:
                    self.assertEqual(
                        reach.windows.select(ordered, math.nextafter(need, 0))[1], None
                    )
                    self.assertIsNotNone(reach.windows.select(ordered, need)[1])

    def test_units(self):
        for units, v in [
            ("ng/mL", 400),
            ("μg/L", 400),
            ("mg/L", 0.4),
            ("μg/mL", 0.4),
            ("nM", 1000),
            ("μM", 1),
        ]:
            self.assertAlmostEqual(
                verify_groups.micromolar(
                    {"peak": str(v), "mass": "400", "units": units}
                ),
                1,
            )
        with self.assertRaises(KeyError):
            verify_groups.micromolar({"peak": "1", "mass": "400", "units": "mg"})
        with self.assertRaises(ValueError):
            verify_groups.micromolar({"peak": "0", "mass": "400", "units": "mg/L"})

    def test_source_filter(self):
        self.assertEqual(len(reach.load("review.csv")), 24)
        self.assertEqual(len({r["name"] for r in reach.load("review.csv")}), 18)
        self.assertEqual(reach.rank(True, 4, 1, 1), "free at least four times total")
        self.assertEqual(reach.rank(True, 4, 1, 1.001), "")
        self.assertFalse(reach.rank(False, 4, 1, 0.5))
        self.assertEqual(reach.rank(True, 4, 1, 0.5), "no pair even at total")
        original = verify_groups.load

        def wrong(name):
            rows = original(name)
            if name == "review.csv":
                rows = [dict(r, route="wrong") for r in rows]
            return rows

        with (
            patch.object(verify_groups, "load", side_effect=wrong),
            self.assertRaises(ValueError),
        ):
            verify_groups.local_records()

    def test_group_summaries(self):
        self.assertEqual(len(self.groups), len({r["arm"] for r in self.groups}))
        for r in self.groups:
            self.assertLessEqual(float(r["free_min_uM"]), float(r["free_max_uM"]))
            self.assertLessEqual(float(r["free_max_uM"]), float(r["total_uM"]))
            self.assertLessEqual(int(r["all"]), int(r["some"]))
            self.assertLessEqual(int(r["some"]), int(r["total_all"]))
            self.assertLessEqual(int(r["two_plates_at_low"]), int(r["all"]))
            if r["tier"] == "group":
                if reach.alarm(r):
                    self.assertEqual(
                        (reach.lab.STUDY, r["name"]), ("osteo", "azacitidine")
                    )
                    self.assertIn(r["arm"], ["AZ1", "AZ3"])
                for key in ("wells_direct", "wells_particle"):
                    self.assertNotIn(reach.windows.CLEAR, r[key])
        for r in self.flags:
            self.assertEqual(
                sum(int(r[k]) for k in ["always_pair", "sometimes_pair", "never_pair"]),
                int(r["group_summaries"]),
            )
            self.assertGreater(int(r["group_summaries"]), 0)

    def test_alternative_peaks(self):
        arms = verify_groups.unique(self.groups, "arm")
        self.assertEqual(
            [arms["CC" + str(n)]["peak"] for n in range(1, 5)],
            ["121", "59", "124", "98"],
        )
        self.assertEqual(
            sum(
                r["name"] == "azacitidine" and r["tier"] == "group" for r in self.groups
            ),
            8,
        )
        for k in ["CC1", "CC2", "CC3", "CC4"]:
            self.assertEqual(arms[k]["direct"], reach.windows.FAIL)
        if reach.lab.STUDY == "copd":
            self.assertAlmostEqual(float(arms["SJ1"]["free_min_uM"]), 0.589)
            self.assertEqual(arms["SJ1"]["total_all"], "0")
            self.assertEqual(arms["FU1"]["some"], "1")
            self.assertEqual(arms["FU1"]["all"], "0")
        elif reach.lab.STUDY == "osteo":
            self.assertEqual(
                [arms["EN" + str(n)]["all"] for n in range(1, 7)], ["0"] * 4 + ["1"] * 2
            )
            self.assertEqual(arms["CL2"]["all"], "1")
            self.assertEqual(arms["IB2"]["summary"], "median")
        else:
            self.assertEqual(arms["RI1"]["total_all"], "0")

    def test_lower_pairs(self):
        bone = reach.lab.STUDY == "osteo"
        self.assertEqual(
            {r["name"] for r in self.assessed if int(r["may_clear"])},
            {"pralatrexate", "azacitidine"} if bone else set(),
        )
        self.assertEqual(
            {r["name"] for r in self.assessed if int(r["wells_may_clear"])},
            {"pralatrexate"} if bone else set(),
        )
        self.assertFalse(tally(self.gaps, "wells_ever_clear"))
        for r in self.gaps:
            if int(r["wells_prior_all"]):
                self.assertEqual(r["wells_prior_direct"], reach.windows.FAIL)
                self.assertEqual(r["wells_prior_particle"], reach.windows.FAIL)
        if bone:
            k = next(r["key"] for r in self.assessed if r["name"] == "pralatrexate")
            for mode in ("profile", "wells"):
                d = reach.lab.load()[2][mode, k]
                h, l = reach.windows.select(d, 1.12)
                self.assertEqual((d[h].anchor, d[l].anchor), (0.625, 0.625))
                self.assertEqual(
                    reach.windows.verdict(d[h], d[l], "agree"), reach.windows.CLEAR
                )


if __name__ == "__main__":
    unittest.main()
