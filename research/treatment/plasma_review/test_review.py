"""Check conversions, withheld material and the exact dose boundaries."""

import math
import unittest
from dataclasses import replace

from cohort import close, lab, nominal, read, scope, states, tag, verify, windows
from compare import match
from evaluate import NAMES, check_fraction, converted, product


class Observations(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.c, cls.refs, cls.data = lab.load()
        cls.new = lab.index(read("current.csv"))
        cls.compounds = lab.index(read("binding.csv"))
        cls.sources = lab.index(read("literature.csv"), "source_id")
        cls.scope = lab.index(read("scope.csv"))
        cls.update = lab.index(read("updates.csv"))
        cls.active = scope(cls.c, list(cls.scope.values()))

    def test_integrity(self):
        verify()

    def test_prior(self):
        self.assertEqual(self.new.keys(), self.c.keys())
        self.assertEqual(
            {k for k, d in self.new.items() if self.c[k] != d}, self.update.keys()
        )
        self.assertTrue(self.update.keys() <= self.active)
        all_new = {r["key"] for r in read("inventory.csv")}
        self.assertEqual(self.active, all_new)
        self.assertEqual(
            sum(
                len(x["pair_missing_peak"].split("|"))
                for x in self.scope.values()
                if x["priority"] == "1"
            ),
            70,
        )
        self.assertEqual(
            sum(
                len(x["studies"].split("|"))
                for x in self.scope.values()
                if x["priority"] == "1"
            ),
            85,
        )
        total, unknown, first, again, discord = {
            "copd": (529, 360, 118, 8, 8),
            "osteo": (329, 168, 72, 2, 6),
            "alz": (193, 183, 46, 1, 1),
        }[lab.STUDY]
        self.assertEqual(len(self.new), total)
        self.assertEqual(len(read("gaps.csv")), unknown)
        self.assertEqual(len(self.update), again)
        self.assertEqual(
            sum(r["result"] == "Too little data" for r in self.new.values()), unknown
        )
        self.assertEqual(len(read("agreement.csv")), first)
        self.assertEqual(
            sum(int(r["changed_coverage"]) for r in read("agreement.csv")), discord
        )
        self.assertEqual(
            [r["name"] for r in self.update.values() if r["result"] == "Fell short"],
            ["pritelivir"] if lab.STUDY == "copd" else [],
        )
        for k, r in self.compounds.items():
            if k in self.new and r["action"] not in ("new", "binding"):
                self.assertEqual(self.c[k], self.new[k])

    def test_compare_both_sources(self):
        old = lab.index(lab.read("clinical_overlap/alternatives.csv"))
        pairs = lab.index(read("agreement.csv"))
        self.assertEqual(pairs.keys(), old.keys())
        for k, r in pairs.items():
            for label in ("1", "2", "between"):
                for name, key in (("direct", "outcome"), ("particle", "pg")):
                    calc = {NAMES[z] for z in r[name + "_" + label].split(" | ")}
                    self.assertEqual(calc, set(old[k][key + "_" + label].split("|")), k)
            self.assertTrue(close(r["free_fold"], old[k]["factor"]))
            for end in ("1", "2"):
                self.assertEqual(bool(r["low_uM_" + end]), r["pair_" + end] == "pair")
                if r["pair_" + end] == "pair":
                    self.assertEqual(r["direct_" + end], windows.FAIL)
        one = next(r for r in read("database.csv") if r["name"] == "acetaminophen")
        if one["key"] in pairs:
            original = next(
                v for v in lab.read("extended/enrolled.csv") if v["key"] == one["key"]
            )
            for col, new in [
                ("unit", "MICROMOLAR"),
                ("bound_1", "10"),
                ("inchikey", "bad"),
            ]:
                with self.subTest(c=col), self.assertRaises(ValueError):
                    match(original, {**one, col: new})

    def test_source_units(self):
        raw = self.sources["PR1"]
        drug = self.compounds[raw["key"]]
        for val, unit in [
            (1.36, "ug/mL"),
            (1.36, "mg/L"),
            (1360, "ng/mL"),
            (1360, "ug/L"),
        ]:
            peak, ref = converted({**raw, "units": unit, "peak": val}, drug)
            self.assertAlmostEqual(peak, 3.3788736, places=7)
            self.assertAlmostEqual(ref[2], 0.091229587, places=8)
            self.assertAlmostEqual(ref[3], 0.094608461, places=8)
        for fields in (
            {"key": "other"},
            {"name": "form"},
            {"participants": 0.5},
            {"peak": "inf"},
            {"peak": "0"},
        ):
            with self.subTest(fields=fields), self.assertRaises(ValueError):
                converted({**raw, **fields}, drug)
        with self.assertRaises(KeyError):
            converted({**raw, "units": "ng/g"}, drug)
        with self.assertRaises(ValueError):
            converted(raw, {**drug, "basis": "ceiling"})
        with self.assertRaises(ValueError):
            product(
                raw,
                [{"ingredient": "PRITELIVIR", "route": "INJECTION", "country": "US"}],
            )
        with self.assertRaises(ValueError):
            product(
                raw, [{"ingredient": "PRITELIVIRX", "route": "ORAL", "country": "US"}]
            )
        self.assertEqual(self.sources["AP1"]["units"], "ug/mL")
        self.assertAlmostEqual(
            converted(self.sources["AP1"], self.compounds["CHEMBL112"])[0],
            27.7842,
            places=4,
        )
        for r in read("human.csv"):
            d = self.compounds[r["key"]]
            self.assertEqual(r["source_structure"] == d["inchikey"], r["exact"] == "1")
            if r["exact"] == "1":
                check_fraction(d, float(r["fraction_free"]))

    def test_whole_range(self):
        for row in read("results.csv"):
            k = row["key"]
            lo, hi = float(row["lower_uM"]), float(row["upper_uM"])
            for summary in ("profile", "wells"):
                grid = self.data[summary, k]
                for part in ("all", "two plates"):
                    lev = {
                        v: m for v, m in grid.items() if part == "all" or m.plates >= 2
                    }
                    for a, b in (
                        (lo, hi),
                        (lo / 2, hi * 2),
                        (lo / 2, float(row["total_max_uM"])),
                    ):
                        seq = list(states(lev, a, b))
                        self.assertEqual(seq[0]["from_uM"], a)
                        self.assertEqual(seq[-1]["until_uM"], b)
                        self.assertEqual(
                            [r["include_right"] for r in seq],
                            [0] * (len(seq) - 1) + [1],
                        )
                        for segment in seq:
                            for num in {
                                segment["from_uM"],
                                segment["until_uM"]
                                if segment["include_right"]
                                else math.nextafter(segment["until_uM"], -math.inf),
                            }:
                                eligible = sorted(
                                    [q for q in lev if q <= num], reverse=True
                                )
                                upper = eligible[0] if eligible else ""
                                lower = next(
                                    (v for v in eligible[1:] if upper >= 2 * v), ""
                                )
                                self.assertEqual(
                                    (segment["high_uM"], segment["low_uM"]),
                                    (upper, lower),
                                )
                                self.assertEqual(len(eligible), segment["count"])
                                self.assertNotIn(
                                    windows.CLEAR,
                                    (segment["direct"], segment["particle"]),
                                )
        k = next(k for k, v in self.c.items() if v["gap"] != "material")
        v = next(iter(self.data["profile", k].values()))
        grid = {a: replace(v, dose=a) for a in [1.0, 2.0, 4.0]}
        self.assertEqual(
            [x["high_uM"] for x in states(grid, 1.0, 4.0)], [1.0, 2.0, 4.0]
        )
        self.assertEqual(tag(nominal(grid, math.nextafter(2.0, 0))), "no pair")
        self.assertEqual(tag(nominal(grid, 2.0)), "pair")
        self.assertEqual(nominal(grid, 4.0)["low_uM"], 2.0)

    def test_no_invented_pairs(self):
        gaps = lab.index(read("gaps.csv"))
        for k, v in self.update.items():
            if v["source"] == "total upper bound":
                self.assertEqual(v["result"], "Too little data")
                self.assertEqual(float(v["peak_min"]), 0)
            if v["name"] == "daunorubicin":
                self.assertLess(float(v["peak_min"]), float(v["first_possible_pair"]))
                self.assertGreater(
                    float(v["peak_max"]), float(v["first_possible_pair"])
                )
                self.assertEqual(v["result"], "Too little data")
            if v["name"] == "pritelivir":
                self.assertEqual(
                    (v["repeat_check"], v["repeat_result"]),
                    ("Needs more readings", "no level"),
                )
                pair = nominal(self.data["profile", k], float(v["peak_min"]))
                self.assertEqual((pair["high_direct"], pair["low_direct"]), (0, 1))
                self.assertEqual((pair["high_particle"], pair["low_particle"]), (0, 1))
                self.assertEqual((pair["high_plates"], pair["low_plates"]), (1, 1))
                repeat = nominal(self.data["wells", k], float(v["peak_min"]))
                self.assertEqual((repeat["high_direct"], repeat["low_direct"]), (0, 0))
            if v["name"] == "trimebutine" and lab.STUDY == "osteo":
                self.assertEqual(
                    (gaps[k]["need_pair"], gaps[k]["need_gene_match"]), ("1", "2")
                )
                self.assertEqual(read("partial.csv")[0]["high_plates"], "2")
        original = lab.index(lab.read("missing_levels/gaps.csv"))
        for k, r in gaps.items():
            if k not in self.update:
                self.assertEqual(r, original[k])
        self.assertEqual(
            {v["key"] for v in read("repeat_status.csv")},
            {k for k, r in self.new.items() if r["gap"] != "material"},
        )
        for v in read("pairs.csv"):
            self.assertEqual(v["verdict"], self.new[v["key"]]["result"])


if __name__ == "__main__":
    unittest.main()
