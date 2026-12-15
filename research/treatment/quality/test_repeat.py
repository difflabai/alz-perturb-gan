"""Protect the distinction between a quality flag and a gene measurement."""

import unittest
from collections import Counter

from repeat import (
    MISS,
    UNKNOWN,
    attempts,
    audit,
    bands,
    check_windows,
    detail,
    fixed_exclusion,
    index,
    keeps_pair,
    label,
    load,
    orders,
    review,
)


def sample(d, p, f=1, q=1, s="sig"):
    return {
        "dose": d,
        "rna_plate": p,
        "profile_pass": f,
        "qc_pass": q,
        "sig_id": s,
        "failure_mode": "count_cv" if not q else "",
    }


def observation(x, pass_gene):
    return {
        "dose": x,
        "outcome": "pass" if pass_gene else "fail",
        "pg": "fail",
        "growth": "clear",
    }


class RepeatAudit(unittest.TestCase):
    def test_same_plate_cannot_give_two_votes(self):
        self.assertFalse(detail([sample(1, "A"), sample(1, "A")])["two_plates"])
        x = detail([sample(1, "A"), sample(1, "B", s="other")])
        self.assertTrue(x["two_plates"])
        self.assertFalse(x["per_profile"])
        self.assertTrue(x["all_pass"])
        x = detail([sample(1, "A"), sample(1, "B"), sample(1, "C", q=0)])
        self.assertTrue(x["per_profile"])
        self.assertFalse(x["all_pass"])

    def test_failed_profiles_are_inventory_only(self):
        rows = [sample(1, "A", 0, 0), sample(1, "B", 0), sample(2, "A", s="2")]
        z = attempts(rows, 2, {"selected_missing_uM": "1|2"})
        self.assertEqual(z["one_plate_each"], 1)
        self.assertEqual(z["two_plates_each"], 0)
        self.assertEqual(z["failed_count_cv"], 1)
        self.assertEqual(z["good_in_failed_profiles"], 1)
        self.assertEqual(z["failed_with_two_good_plates"], 0)
        self.assertEqual(z["well_at_request"], 2)
        self.assertEqual(attempts(rows, 1.9, None)["two_attempted"], 0)
        with self.assertRaises(ValueError):
            attempts(rows, 1.9, {"selected_missing_uM": "2"})

    def test_bands_need_both_endpoints_separated(self):
        a = [sample(1, "A"), sample(1.25, "B"), sample(2.5, "A"), sample(2.5, "B")]
        self.assertFalse(bands(a, 1.249))
        self.assertEqual(bands(a, 1.25), (1, 1.25, 2.5, 2.5))
        self.assertFalse(bands(a[:2] + [sample(2.49, "A"), sample(2.49, "B")], 1.5))
        self.assertFalse(bands(a[:2] + [sample(2.5, "A")] * 2, 1.25))
        self.assertTrue(bands([*a, sample(1, "B")], 1.0))

    def test_keep_all_exposure_boundaries(self):
        obs = [observation(x, x != 1) for x in (1, 2, 4)]
        steps = check_windows(obs, 2, 4)
        self.assertEqual([v[3] for v in steps], [audit.RNA, audit.PASS])
        self.assertEqual([v[4] for v in steps], [audit.RNA, audit.RNA])
        self.assertEqual(label(steps, False), "Review changed result")
        e = {d: detail([sample(d, "a"), sample(d, "b")]) for d in (1, 2, 4)}
        self.assertFalse(fixed_exclusion(steps, e))
        self.assertTrue(fixed_exclusion(steps[:1], e))
        e[4] = detail([sample(4, "a")])
        got = keeps_pair(
            [{"lower_uM": 1, "higher_uM": 2}, {"lower_uM": 2, "higher_uM": 4}], e
        )
        self.assertEqual(got["original_levels"], 3)
        self.assertEqual(got["levels_to_repeat"], 1)
        self.assertEqual(got["two_plates"], 0)
        self.assertEqual(
            label(check_windows(obs[:1], 1, 4), False), "Needs more readings"
        )

    def test_all_cases_and_matching_methods(self):
        summary, levels, windows = review(load())
        self.assertTrue(levels and windows)
        q = index(summary)
        self.assertIn(len(q), (529, 329, 193))
        original = [r for r in summary if r["original"] == MISS]
        expected = {529: (115, 7, 44), 329: (114, 6, 37), 193: (10, 0, 0)}[len(q)]
        tally = Counter(r["repeat_check"] for r in original)
        self.assertEqual(
            tuple(
                tally[n]
                for n in (
                    "Same levels",
                    "Other levels fell short",
                    "Needs more readings",
                )
            ),
            expected,
        )
        for r in summary:
            if r["original"] == UNKNOWN:
                self.assertFalse(r["two_plates"])
                self.assertFalse(r["two_plates_within_1_25"])
                self.assertFalse(r["well_at_request"])
            else:
                self.assertEqual(r["reselected_direct"], r["reselected_particle"])
                self.assertGreaterEqual(r["two_plates"], r["per_profile"])
                self.assertGreaterEqual(r["two_plates"], r["all_pass"])
        match = [r for r in orders(summary) if r["selection"] == "two_plates"]
        self.assertEqual(
            {r["pairs"] for r in match}, {{529: 71, 329: 47, 193: 7}[len(q)]}
        )
        for row in match:
            if row["status"] == "failed fit":
                self.assertEqual(row["saved"], "")


if __name__ == "__main__":
    unittest.main()
