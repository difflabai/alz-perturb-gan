"""Independent checks of two-dose selection, denominators, repeat counts and containment."""

import math
import unittest
from collections import Counter

from compare import RAW, REFERENCE, ranges
from routes import STUDY, convert, index, needed, prior


def table(name):
    return prior.read("other_routes/" + name + ".csv")


def chosen(levels, cap):
    ok = [x for x in levels if x <= cap]
    hi = max(ok, default=None)
    lo = max((x for x in ok if 2 * x <= hi), default=None)
    return hi, lo


class Check(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = prior.inputs()[1]
        cls.readings = table("screen")
        cls.meds = index(table("medicines"))
        cls.pairs = table("pairs") if STUDY != "alz" else []
        cls.groups = index(table("groups"), "group")

    def test_units(self):
        for unit, v in [
            ("ng/mL", 500),
            ("μg/mL", 0.5),
            ("mg/L", 0.5),
            ("pg/mL", 500_000),
            ("nM", 1000),
            ("μM", 1),
        ]:
            self.assertAlmostEqual(convert(v, unit, 500), 1)
        for unit in ("ng × eq/mL", "unit/mL", "", "ng"):
            self.assertIsNone(convert(1, unit, 500))
        for bad in (-1, 0, math.nan, math.inf):
            self.assertRaises(ValueError, convert, bad, "ng/mL", 500)
        self.assertEqual(needed([1, 1.999999, 2]), (1, 2))
        self.assertEqual(needed([1, 1.999999]), (1, None))
        with self.assertRaises(ValueError):
            list(ranges({}, 3, 1))

    def test_catalogue(self):
        spec = {
            "copd": (128, 47, 99, 41, 12, 17, 2, 4),
            "osteo": (50, 18, 50, 18, 8, 10, 1, 5),
            "alz": (33, 14, 28, 12, 0, 0, 0, 0),
        }
        a = [r for r in self.readings if r["status"] == "Screened"]
        checks = [
            sum(int(r[view + "_" + col]) for r in self.meds.values())
            for col in ("lead_at_total", "pair_at_lower")
            for view in ("profile", "wells")
        ]
        self.assertEqual(
            (
                len(index(self.readings, "id")),
                len(self.meds),
                len(a),
                len({r["key"] for r in a}),
                *checks,
            ),
            spec[STUDY],
        )
        for r in self.readings:
            self.assertNotIn(r["route"].upper(), r["original_routes"].split("|"))
            self.assertEqual(r["total_uM"] != "", r["status"] == "Screened")
            if r["status"] != "Screened":
                self.assertEqual(r["wells_total_pair"], "")
                continue
            cap = float(r["total_uM"])
            self.assertLessEqual(float(r["free_max_uM"]), cap)
            for view in ("profile", "wells"):
                for col, limit in (
                    ("total", cap),
                    ("lower", float(r["free_min_uM"])),
                    ("upper", float(r["free_max_uM"])),
                ):
                    a, b = chosen(self.data[view, r["key"]], limit)
                    self.assertEqual(
                        int(r[view + "_" + col + "_one"]), int(a is not None)
                    )
                    self.assertEqual(
                        int(r[view + "_" + col + "_pair"]), int(b is not None)
                    )

    def test_groups(self):
        for r in self.pairs:
            group = self.groups[r["group"]]
            self.assertEqual(group["key"], r["key"])
            self.assertGreaterEqual(int(group["n"]), 2)
            if r["scenario"] == RAW:
                self.assertIn(r["group"], ["M1", "M2"])
            d = self.data[r["view"], r["key"]]
            a, b = float(r["lower_uM"]), float(r["upper_uM"])
            self.assertGreaterEqual(b, a)
            for cap in [
                a,
                b if int(r["include_upper"]) else math.nextafter(b, -math.inf),
            ]:
                h, l = chosen(d, cap)
                self.assertEqual(h, float(r["high"]) if r["high"] else None)
                self.assertEqual(l, float(r["low"]) if r["low"] else None)
                if l:
                    self.assertFalse(d[h].direct and d[l].direct)
                    self.assertFalse(d[h].particle and d[l].particle)
                    self.assertEqual(r["direct"], prior.FAIL)
                    self.assertEqual(r["particle"], prior.FAIL)
                else:
                    self.assertEqual(r["direct"], prior.NOPAIR)
        original = [
            r
            for r in self.pairs
            if r["scenario"] == REFERENCE
            and r["kind"] in ("Group peak", "Cancer study")
            and r["low"]
        ]
        for view in prior.VIEWS:
            rows = [r for r in original if r["view"] == view]
            self.assertEqual(
                len(rows),
                {
                    "copd": {"wells": 7, "profile": 6},
                    "osteo": {"wells": 6, "profile": 4},
                    "alz": {"wells": 0, "profile": 0},
                }[STUDY][view],
            )
        if STUDY != "alz":
            self.assertEqual(len(table("options")), {"copd": 107, "osteo": 70}[STUDY])
            self.assertTrue(
                all(
                    x["direct"] == x["particle"] == prior.FAIL for x in table("options")
                )
            )
            self.assertTrue(
                all(
                    x["both_available"] == "1"
                    and x["wells"] == x["wells_particle"] == prior.FAIL
                    for x in table("exact")
                )
            )

    def test_plates(self):
        z = table("plates")
        self.assertEqual(len({(r["key"], r["plate"], r["level"]) for r in z}), len(z))
        self.assertEqual(len(z), 5 if STUDY == "alz" else 13)
        self.assertEqual(
            {k for k in self.meds if self.meds[k]["wells_groups_two"] != "0"},
            {
                "copd": {"CHEMBL45", "CHEMBL571546", "CHEMBL1754"},
                "osteo": {"CHEMBL45", "CHEMBL571546"},
                "alz": set(),
            }[STUDY],
        )
        for a, b, c in (
            ("direct", "cutoff", "hit"),
            ("particle", "particle_cutoff", "particle_hit"),
        ):
            self.assertTrue(
                all((float(r[a]) > float(r[b])) == bool(int(r[c])) for r in z)
            )
            self.assertEqual(sum(int(r[c]) for r in z), int(STUDY == "alz"))
        if STUDY == "osteo":
            self.assertEqual(
                sorted(
                    Counter(
                        r["level"] for r in z if r["name"] == "tirbanibulin"
                    ).values()
                ),
                [1, 2],
            )
        if STUDY == "alz":
            self.assertEqual(sum(int(r["adjusted_hit"]) for r in z), 2)
            self.assertTrue(all(r["level"] == "10.0" for r in z))
            self.assertEqual(len(table("visit_levels")), 2)
            self.assertTrue(
                all(
                    r["particle"] == r["direct"] == "False" and not r["pair_uM"]
                    for r in table("visit_levels")
                )
            )


if __name__ == "__main__":
    unittest.main()
