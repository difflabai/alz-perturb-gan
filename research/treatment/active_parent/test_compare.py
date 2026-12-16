"""Independent checks on the published stress test. Run from this directory."""

import itertools
import math
import unittest
import xml.etree.ElementTree as et
from collections import Counter, defaultdict
from types import SimpleNamespace

import compare as c
import exposures as pk
import fit_chart as chart

EXPECTED = {
    "copd": (25, 11, 0, 8, 6, 8, 5, 4, 2, 46, 36, 11, 7, 146),
    "osteo": (12, 4, 1, 6, 1, 2, 0, 4, 2, 28, 25, 10, 8, 230),
    "alz": (24, 14, 2, 4, 4, 9, 6, 10, 6, 24, 20, 0, 0, 443),
}


def read(file):
    return pk.read(file)


class Evidence(unittest.TestCase):
    def test_sources(self):
        parents, arms = pk.review()
        self.assertEqual(
            (len(arms), len(parents), sum(map(len, arms.values()))), (48, 48, 124)
        )
        self.assertEqual(
            sum(any(x["free_min_uM"] is not None for x in a) for a in arms.values()), 38
        )
        index = {x["code"]: x for v in arms.values() for x in v}
        self.assertEqual(set(index), {x["code"] for x in read("levels.csv")})
        for s in read("studies.csv"):
            a = index[s["code"]]
            if s["evidence"] not in {"group", "measured free"}:
                self.assertTrue(all(a[k] is None for k in a if k.endswith("_uM")))
                continue
            factor = 1000 if s["units"] == "ug/mL" else 1
            mass = float(parents[a["key"]]["mass"])
            top = factor * float(s["peak"]) / mass
            bottom = (
                factor * float(s["peak"]) / (mass + 36.461 * (s["name"] == "midodrine"))
            )
            if s["evidence"] == "measured free":
                self.assertIsNone(a["total_max_uM"])
                self.assertAlmostEqual(a["free_min_uM"], top)
            else:
                self.assertAlmostEqual(a["total_min_uM"], bottom)
                self.assertAlmostEqual(a["total_max_uM"], top)
                if s["low_free_pct"]:
                    self.assertAlmostEqual(
                        a["free_min_uM"], float(s["low_free_pct"]) * 0.01 * bottom
                    )
                    self.assertAlmostEqual(
                        a["free_max_uM"], float(s["high_free_pct"]) * 0.01 * top
                    )
                else:
                    self.assertIsNone(a["free_min_uM"])
                    self.assertIsNone(a["free_max_uM"])

    def test_units(self):
        for units, peak in [("ng/mL", 1000), ("ug/mL", 1), ("ug/L", 1000), ("uM", 2)]:
            x = {
                "peak": peak,
                "matrix": "plasma",
                "units": units,
                "evidence": "group",
                "mass_basis": "parent",
                "context": "x",
                "peak_source": "source",
                "binding_source": "evidence",
                "low_free_pct": 0,
                "high_free_pct": 1,
            }
            self.assertEqual(
                pk.concentrations(x, 500), ("estimated free", 2, 2, 0, 0.02)
            )
            x["low_free_pct"] = 2
            with self.assertRaises(ValueError):
                pk.concentrations(x, 500)

    def test_not_interchangeable(self):
        x = {k["code"]: k for k in read("levels.csv")}
        for code in ("SI1", "FE1", "BI1", "BC1", "PA1", "TC1", "TC4"):
            self.assertEqual(x[code]["free_max_uM"], "")
            self.assertEqual(x[code]["total_max_uM"], "")
        self.assertEqual(x["DT1"]["kind"], "measured free")
        self.assertEqual(x["TE1"]["kind"], "total only")
        self.assertLess(float(x["AB3"]["free_max_uM"]), 0.054)
        self.assertGreater(float(x["AB2"]["free_min_uM"]), 0.018)

    def test_reuses_frozen_lists(self):
        q = read("decisions.csv")
        z = read("plans.csv")
        self.assertEqual({s["key"] for s in z}, c.focus.menu().keys())
        self.assertEqual(len(z), len({s["key"] for s in z}))
        self.assertEqual(
            {s["key"] for s in z + read("excluded.csv")},
            {s["key"] for s in c.r.read("outside_growth/next.csv")},
        )
        self.assertEqual(len(q), len({s["key"] for s in q}))
        self.assertFalse(any(x["any_direct_clear"] == "True" for x in q))
        n = Counter(x["after"] for x in z)
        a = next(
            x
            for x in read("lists.csv")
            if x["policy"] == "any revised" and x["scope"] == "all"
        )
        self.assertEqual(
            (
                len(z),
                n["unchanged"],
                n["change pair"],
                n["no alternative"],
                n["unresolved"],
                sum(x["support"] == "strict" for x in z),
                len(chart.STRICT),
                sum(int(x["lists"]) > 0 for x in z),
                sum(int(x["lists"]) > 0 and x["kept"] == "True" for x in z),
                len(q),
                sum(int(x["free_groups"]) > 0 for x in q),
                sum(x["result"] == "Fell short" for x in q),
                sum(
                    x["result"] == "Fell short" and x["all_direct_short"] == "True"
                    for x in q
                ),
                int(a["touched"]),
            ),
            EXPECTED[c.r.STUDY],
        )

    def test_complete_pair(self):
        prior = c.focus.menu()
        allowed = {
            a["plan"]: a
            for a in c.r.read("outside_growth/menu.csv.gz")
            if a["qualifies"] == "True"
        }
        for x in read("plans.csv"):
            self.assertEqual(float(x["fixed_high"]), float(prior[x["key"]]["high_uM"]))
            if x["kept"] != "True":
                self.assertFalse(x["new_plan"])
                continue
            q = allowed[x["new_plan"]]
            self.assertEqual(q["key"], x["key"])
            self.assertEqual(float(q["high"]), float(x["new_high"]))
            self.assertEqual(float(q["low"]), float(x["new_low"]))
            self.assertLessEqual(2 * float(q["low"]), float(q["high"]))
            need = float(x["new_required"])
            self.assertGreaterEqual(
                need, max(float(q["high"]), float(x["new_screen_high"]))
            )
            self.assertLessEqual(
                need, min(float(q["design_limit"]), float(x["min_free"]))
            )
            if x["support"] != "one lab":
                self.assertGreaterEqual(int(x["new_second_n"]), 3)
                self.assertLessEqual(float(x["new_second_high"]), need)
                self.assertLessEqual(
                    2 * float(x["new_second_low"]), float(x["new_second_high"])
                )
                for u in ("low", "high"):
                    factor = float(x["new_second_" + u]) / float(x["new_" + u])
                    self.assertTrue(0.8 <= factor <= 1.25)
            if x["after"] == "change pair":
                self.assertLess(float(x["new_high"]), float(x["fixed_high"]))

    def test_all_arms(self):
        grouped = defaultdict(list)
        for x in read("by_group.csv"):
            grouped[x["key"]].append(x)
        for x in read("plans.csv"):
            got = grouped[x["key"]]
            self.assertEqual(
                {g["code"] for g in got},
                {a["code"] for a in read("studies.csv") if a["name"] == x["name"]},
            )
            scored = [g for g in got if g["all_fit"]]
            self.assertEqual(
                x["assessment"] == c.ALL,
                bool(scored) and all(g["all_fit"] == "True" for g in scored),
            )
            for g in scored:
                self.assertEqual(
                    g["covers_low"] == "True",
                    float(g["limit_lo"]) >= float(x["fixed_required"]),
                )
                if g["all_fit"] == "True":
                    self.assertEqual((g["any_fit"], g["covers_low"]), ("True", "True"))

    def test_differences(self):
        s = c.r.lists()
        unknown = {x["key"] for x in c.r.local("all.csv") if x["result"] != c.r.MISS}
        choices = {x["key"] for x in read("plans.csv") if x["kept"] == "True"}
        diff = [(a ^ b) & unknown for a, b in itertools.combinations(s.values(), 2)]
        self.assertEqual(528, len(diff))
        self.assertEqual(EXPECTED[c.r.STUDY][-1], sum(bool(z & choices) for z in diff))
        self.assertFalse(any(z and z <= choices for z in diff))

    def test_closed_lower_and_open_upper(self):
        p = {"high": 1, "low": 0.5, "required": 1.125}
        v = [{2}, {3}]
        for bounds, result in [
            ((1, 1), (False, False)),
            ((1, 1.125), (False, True)),
            ((1.125, 1.125), (True, True)),
            ((1.125, 2), (False, True)),
            ((2, 2), (False, False)),
            ((1.125, math.nextafter(2, 0)), (True, True)),
        ]:
            self.assertEqual(result, c.compatible(v, p, *bounds))

    def test_interval_replay(self):
        fake = SimpleNamespace(direct=True, particle=False, agree=False, growth="clear")
        vals = {0.1: fake, 0.2: fake, 1: fake}
        self.assertEqual([k["high"] for k in c.recorded(vals, 0, 1)], [None, 0.2, 1])
        self.assertEqual([k["high"] for k in c.recorded(vals, 1, 1)], [1])
        self.assertEqual([k["high"] for k in c.recorded(vals, 0, 0.1)], [None])

    def test_chart(self):
        svg = et.fromstring(chart.chart())
        self.assertEqual(svg.attrib["role"], "img")
        self.assertEqual(sum(chart.N.values()), chart.TOTAL)
        for key in chart.DATA:
            self.assertIn("#blood-fit", chart.note(key))
        self.assertNotIn("unknown", chart.note("nobody"))


if __name__ == "__main__":
    unittest.main()
