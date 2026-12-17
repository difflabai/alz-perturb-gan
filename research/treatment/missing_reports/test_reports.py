import unittest

from compare import USE, classification, read, single, summarize
from display import verify
from registry import replay


class Comparisons(unittest.TestCase):
    def test_replay(self):
        replay(check=True)
        summarize(check=True)
        verify()

    def test_no_double_count(self):
        records = single(read("trials.csv"), "trial")
        keys = set()
        for t in records.values():
            self.assertEqual(t["used"] == "1", t["classification"] in USE)
            if t["used"] == "1":
                self.assertTrue(t["sources"])
                keys.add(t["trial"])
        rows = read("medicines.csv")
        self.assertEqual(
            {x for r in rows for x in r["trial_ids"].split("|") if x}, keys
        )
        for m in rows:
            self.assertEqual(
                int(m["usable"]), len({x for x in m["trial_ids"].split("|") if x})
            )
            self.assertEqual(
                int(m["first_main"]),
                int(bool(int(m["usable"])) and not int(m["prior_main"])),
            )

    def test_alias_and_exclusions(self):
        row = {"classification": "marker"}
        self.assertEqual(
            classification("NCT00303277", "atorvastatin", row), "different"
        )
        self.assertEqual(classification("NCT00303277", "simvastatin", row), "marker")
        self.assertFalse(
            USE.intersection(
                {
                    "marker",
                    "partial",
                    "outside",
                    "uncertain",
                    "different",
                    "mixture",
                    "missing",
                }
            )
        )
        for m in read("medicines.csv"):
            if m["planned"] == "1":
                self.assertEqual(m["usable"], "0")

    def test_manual_link(self):
        sources = {
            r["trial"]
            for r in read("trials.csv")
            if r["source_linked"] == "0" and r["used"] == "1"
        }
        d = read("../common_levels/measurements.csv")[0]["study"]
        self.assertEqual(
            sources,
            {
                "copd": {"NCT02070133"},
                "osteo": set(),
                "alz": {"NCT00053599", "NCT00151502"},
            }[d],
        )


if __name__ == "__main__":
    unittest.main()
