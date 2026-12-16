"""Regression tests against the published data. No internet or private cache required."""

import unittest
from collections import Counter

import audit
from compare import assess, checked, events, get_study, index, people, read, run
from counts import denominators, validate_units

STATS = {
    # reviews, eligible event links, paired rows, old, new, union, lab union, measured serious terms
    "copd": (571, 172, 851, 15, 52, 57, 35, 63),
    "osteo": (112, 101, 114, 4, 8, 11, 6, 281),
    "alz": (263, 49, 380, 21, 35, 45, 42, 21),
}


class TestData(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.study = get_study()
        cls.pairs = read("pairs.csv.gz")
        cls.safety = read("event_pairs.csv")
        cls.items = read("medicines.csv")

    def test_replay(self):
        run(True)
        self.assertEqual(list(audit.run_checks()), read("analysis_checks.csv"))

    def test_coverage(self):
        def keys(field, gap=False):
            return {
                x["key"]
                for x in self.items
                if int(x[field]) and (not gap or x["lab"] == "Too little data")
            }

        n, m, paired, prior, extra, union, gaps, terms = STATS[self.study]
        self.assertEqual(n, len(read("review.csv")))
        self.assertEqual(m, len(read("event_review.csv")))
        self.assertEqual(paired, sum(r["status"] == "paired" for r in self.pairs))
        self.assertEqual(prior, len(keys("prior")))
        self.assertEqual(extra, len(keys("additional")))
        self.assertEqual(union, len(keys("prior") | keys("additional")))
        self.assertEqual(gaps, len(keys("prior", True) | keys("additional", True)))
        self.assertEqual(terms, sum(r["status"] == "paired" for r in self.safety))
        self.assertNotEqual(union, prior + extra)
        self.assertEqual(33, len(read("coverage.csv")) - 3)
        for a in self.items:
            for f in (
                "prior",
                "additional",
                "eligible_events",
                "reported_terms",
                "primary",
            ):
                self.assertEqual(int(a[f]), len(set(a[f + "_ids"].split("|")) - {""}))
            self.assertTrue(int(a["primary"]) <= int(a["additional"]))
            self.assertTrue(
                int(a["reported_terms"])
                <= int(a["event_groups"])
                <= int(a["eligible_events"])
            )

    def test_full_decisions(self):
        cohort = read("frozen.csv")
        for field, filename in [
            ("events", "event_review.csv"),
            ("titles", "review.csv"),
        ]:
            review = read(filename)
            for case in [
                review[:-1],
                review + [review[0]],
                [{**review[0], "name": "different"}] + review[1:],
            ]:
                with self.assertRaises(ValueError):
                    checked(cohort, field, case)

    def test_counts(self):
        q = {"trial": "NCT00000000", "outcome": "1", "time": "Week 4"}
        a = {
            "value": "1.0",
            "section_n": "",
            "outcome_n": "19 Participants",
            "section_label": "Change from baseline",
            "category_label": "",
            "group": "OG001",
        }
        b = {**a, "group": "OG000"}
        self.assertEqual(assess(q, a, b), "paired")
        for field, values in [
            ("value", ["", "nan", "-Inf", "17%"]),
            ("outcome_n", ["", "0 Participants", "14 Events"]),
        ]:
            for v in values:
                self.assertNotEqual(assess(q, a, {**b, field: v}), "paired")
        self.assertEqual(assess(q, {**a, "section_label": "Baseline"}, b), "baseline")
        for invalid in ["20", "-1", "2.75"]:
            with self.assertRaises(ValueError):
                validate_units(
                    {
                        **a,
                        "statistic": "NUMBER",
                        "units": "Participants",
                        "value": invalid,
                    },
                    "19",
                )
        self.assertEqual(denominators(q["trial"], a, b)["with_detail_n"], "")
        a["section_label"] = b["section_label"] = "Week 4 (n=112, 120)"
        a["outcome_n"] = b["outcome_n"] = "123 Participants"
        out = denominators("NCT00159861", a, b)
        self.assertEqual(
            (out["with_detail_n"], out["control_detail_n"]), ("120", "112")
        )
        out = denominators("NCT00159861", {**a, "outcome_n": "113 Participants"}, b)
        self.assertEqual(out["n_source"], "exceeds outcome total")
        self.assertFalse(out["with_detail_n"])

    def test_safety(self):
        self.assertTrue(people({"affected": "0", "at_risk": "50"}))
        for value, total in [
            ("0", "0"),
            ("", "70"),
            ("34", "22"),
            ("-3", "77"),
            ("3", ""),
        ]:
            self.assertFalse(people({"affected": value, "at_risk": total}))
        missing = 0
        for r in self.safety:
            if r["status"] == "no matching term":
                self.assertFalse(
                    r["term"] or r["with_affected"] or r["control_affected"]
                )
                missing += 1
            else:
                for side in ["with", "control"]:
                    self.assertTrue(people(r, side + "_affected", side + "_at_risk"))
        self.assertGreater(missing, 0)
        review = checked(read("frozen.csv"), "events", read("event_review.csv"))
        rec = index(read("records.csv.gz"), ["trial"])
        groups = read("safety.csv")
        target = next(r for r in self.safety if r["status"] == "paired")
        items = read("serious.csv")
        for r in items:
            if (r["trial"], r["position"], r["group"]) == (
                target["trial"],
                target["position"],
                target["with_group"],
            ):
                r["term"] = "wrong term"
        with self.assertRaises(ValueError):
            list(events(review, rec, groups, items))

    def test_disputed_results(self):
        disputed = {
            "osteo": {"NCT00386100": 15},
            "copd": {"NCT01181895": 1, "NCT04930744": 1},
            "alz": {"NCT00406848": 1},
        }
        self.assertEqual(
            Counter(
                p["trial"] for p in self.pairs if p["status"].startswith("conflicting")
            ),
            disputed[self.study],
        )
        audit_rows = list(audit.run_checks())
        for r in audit_rows:
            if r["sign"] == "opposite" or r["interval_and_p"] == "check context":
                self.assertTrue(r["review"])
        if self.study == "osteo":
            ir = next(r for r in self.safety if r["trial"] == "NCT00091949")
            self.assertEqual(
                [
                    ir[c]
                    for c in (
                        "with_affected",
                        "with_at_risk",
                        "control_affected",
                        "control_at_risk",
                    )
                ],
                ["99", "1939", "62", "1937"],
            )
            self.assertEqual(11, sum(r["sign"] == "opposite" for r in audit_rows))
        elif self.study == "copd":
            rate = next(
                r
                for r in read("control_rates.csv")
                if r["trial"] == "NCT01443845" and r["severity"] == "severe"
            )
            self.assertEqual(
                [
                    rate[c]
                    for c in (
                        "with_rate",
                        "control_rate",
                        "safety_with_affected",
                        "safety_control_affected",
                    )
                ],
                ["0.28", "0.29", "0", "3"],
            )
        else:
            follow = [r for r in self.pairs if r["role"] == "follow-up by assignment"]
            self.assertEqual(len(follow), 2)
            met = next(x for x in self.items if x["name"] == "metformin")
            self.assertNotIn(follow[0]["trial"], met["additional_ids"])
            for row in self.pairs:
                if row["trial"] == "NCT04221750":
                    self.assertEqual(row["control_group"], "OG001")


if __name__ == "__main__":
    unittest.main()
