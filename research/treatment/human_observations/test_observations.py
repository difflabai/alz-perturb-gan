"""Check decision boundaries and catch common denominator and unit mistakes."""

import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import display
from archive import flags
from compare_bounds import at, confirmed
from expand import wider
from observations import convert
from scenarios import classify, load_samples
from tables import HERE, STUDY, rows


class Checks(unittest.TestCase):
    def test_groups(self):
        q = confirmed()
        self.assertEqual(sum(r["measure"] == "peak" for r in q), 12)
        self.assertEqual(sum(r["measure"] == "steady state" for r in q), 3)
        for r in q:
            if r["measure"] == "steady state":
                peaks = [
                    float(u["free_uM"])
                    for u in q
                    if u["schedule"] == r["schedule"] and u["stage"].startswith("days")
                ]
                self.assertEqual(len(peaks), 2)
                self.assertLess(float(r["free_uM"]), min(peaks))

    def test_identity(self):
        raw = rows("mass.csv")
        self.assertEqual(len(raw), len({r["inchikey"] for r in raw}))
        records = load_samples()
        self.assertEqual((len(records), len({r["key"] for r in records})), (136, 18))
        self.assertEqual(
            {r["name"] for r in records if r["trial"] == "NCT01014442"},
            {"mycophenolic acid"},
        )
        self.assertEqual(
            [r["n_reading"] for r in records if r["kind"] == "lung fluid total"],
            ["5"] * 3,
        )
        self.assertEqual(
            {
                r["use"]
                for r in records
                if r["trial"] == "NCT02997176" and r["n_reading"] == "2"
            },
            {"two people", "missing"},
        )

    def test_scale(self):
        m = {"x": {"mass": "200"}}
        for s, u in [
            ("2", "ng/mL"),
            ("0.002", "μg/mL"),
            ("2", "mcg/L"),
            ("0.002", "mg/L"),
            ("0.01", "uM"),
        ]:
            self.assertEqual(convert(m, "x", s, u), 0.01)
        self.assertIsNone(convert(m, "x", "NA", "ng/mL"))
        self.assertIsNone(convert(m, "x", "0.2", "ng/mL/mg"))
        self.assertEqual(convert(m, "x", "0.2", "ng/mL/mg", 10), 0.01)
        with self.assertRaises(KeyError):
            convert(m, "x", "2", "ng/mL/hour")
        with self.assertRaises(ValueError):
            convert(m, "x", "0", "μg/mL")

    def test_digests(self):
        x = json.loads((HERE / "extended_registry.json").read_text())
        self.assertEqual(
            [
                x[k]
                for k in ["queries", "studies", "reviewed_unique", "reviewed_studies"]
            ],
            [593, 11476, 430, 231],
        )
        tags = rows("extended_terms.csv.gz")
        self.assertEqual(len(tags), x["flagged"])
        self.assertEqual(
            len({(r["trial"], r["outcome"]) for r in tags if r["reviewed"] == "True"}),
            430,
        )
        first = {
            (r["trial"], r["outcome"], r["key"]): r["digest"] for r in rows("terms.csv")
        }
        found = {
            (r["trial"], r["outcome"], r["key"]): r["sha256"]
            for r in tags
            if r["first"] == r["original_units"] == "True"
        }
        self.assertEqual(first, found)

    def test_nested(self):
        z = {
            "unitOfMeasure": "nanograms per milliliter",
            "classes": [{"categories": [{"title": "unbound"}]}],
        }
        self.assertTrue(flags("x", z, wider)["free_term"])
        self.assertIsNone(flags("x", z))
        self.assertIsNone(
            flags(
                "x", {"unitOfMeasure": "years", "title": "disease free survival"}, wider
            )
        )

    def test_edge(self):
        vals = [
            {
                "start_inclusive_uM": "1",
                "end_exclusive_uM": "2",
                "direct": "gene change fell short",
                "particle": "growth warning",
                "high_plates": "2",
                "low_plates": "2",
            },
            {
                "start_inclusive_uM": "2",
                "end_exclusive_uM": "",
                "direct": "both checks possible",
                "particle": "growth missing",
                "high_plates": "1",
                "low_plates": "2",
            },
        ]
        self.assertIsNone(at(vals, 0.999))
        self.assertEqual(at(vals, 1), 0)
        self.assertEqual(at(vals, 2), 1)
        self.assertTrue(classify(vals, 1, 1.999)["whole_span_missed"])
        self.assertFalse(classify(vals, 1, 2)["whole_span_missed"])
        self.assertTrue(classify(vals, 1, 2)["any_direct"])
        self.assertFalse(classify(vals, 0.999, 1.1)["whole_span_fits"])
        with self.assertRaises(ValueError):
            at(vals, float("nan"))

    def test_locked_results(self):
        expected = {
            "copd": (170, 168, 10, 5),
            "osteo": (161, 157, 10, 5),
            "alz": (10, 8, 2, 1),
        }
        self.assertEqual(
            (
                display.BASE["pair"],
                len(display.ROBUST),
                len(display.PEAK),
                len(display.FITS),
            ),
            expected[STUDY],
        )
        out = rows("replay.csv.gz")
        for r in out:
            if r["pair"] == "True":
                self.assertEqual(
                    (r["direct"], r["particle"]), ("gene change fell short",) * 2
                )
        self.assertEqual(
            {
                r["name"]
                for r in out
                if r["view"] == "profile"
                and r["factor"] == "1"
                and r["original_new_pair"] == "True"
            },
            set() if STUDY == "alz" else {"vismodegib"},
        )
        if STUDY == "alz":
            self.assertEqual(
                {
                    r["name"]
                    for r in rows("brain_plans.csv")
                    if r["both_some_oral"] == "True"
                },
                {"pindolol", "nilotinib", "metoprolol"},
            )
            self.assertEqual(
                sum(
                    r["value"] == "ND" and not r["higher_fits"]
                    for r in rows("fluid.csv")
                ),
                4,
            )


if __name__ == "__main__":
    unittest.main()
