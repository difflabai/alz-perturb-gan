"""Verify every changed decision independently, including interval boundaries."""

import json
import math
import unittest
from collections import Counter

from review import (
    BLANK,
    CEILING,
    HERE,
    OLD,
    apply,
    audit,
    build,
    exposure,
    records,
    resolve,
)

STUDY = json.loads((resolve.BEFORE / "summary.json").read_text())["study"]
# active drug–study rows, different drugs, new failures, unresolved categories
EXPECTED = {
    "copd": (
        24,
        12,
        9,
        {"lower": 215, "single": 50, "close": 1, "uncertain": 3, "blood": 94},
    ),
    "osteo": (
        19,
        11,
        8,
        {"lower": 84, "single": 40, "close": 2, "uncertain": 2, "blood": 43},
    ),
    "alz": (9, 5, 0, {"lower": 152, "single": 7, "blood": 24}),
}


class ClinicalReview(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.previous, cls.refs = records()
        cls.data = resolve.profiles()
        cls.inputs = audit.read(HERE / "sources.csv")
        cls.new = {r["key"]: r for r in audit.read(HERE / "updates.csv")}
        cls.site = {r["key"]: r for r in audit.read(HERE / "current.csv")}

    def test_exact_release(self):
        for path, value in build().items():
            self.assertEqual((HERE / path).read_text(), value)
        import hashlib

        pin = (HERE.parent / "common_levels/SHA256SUMS").read_text().splitlines()
        expected = next(
            r.split()[0] for r in pin if r.endswith("../clinical_levels/current.csv")
        )
        self.assertEqual(
            hashlib.sha256((HERE / "current.csv").read_bytes()).hexdigest(), expected
        )
        self.assertEqual(self.previous.keys(), self.site.keys())
        ns, nd, negative, gaps = EXPECTED[STUDY]
        self.assertEqual((len(self.inputs), len(self.new)), (ns, nd))
        self.assertEqual(self.refs.keys(), self.new.keys())
        self.assertEqual(
            Counter(r["gap"] for r in self.site.values() if r["result"] == BLANK), gaps
        )
        self.assertEqual(
            sum(r["result"] == resolve.MISS for r in self.new.values()), negative
        )

    def test_preserve_prior_results(self):
        old = audit.read(OLD / "current.csv")
        for r in old:
            k = r["key"]
            now = self.site[k]
            if k not in self.refs:
                for col in r:
                    if col == "reason" and r["name"] == "neratinib" and STUDY == "copd":
                        self.assertEqual(now["gap"], "lower")
                    else:
                        self.assertEqual(r[col], now[col], (k, col))
            else:
                self.assertEqual(r["result"], BLANK)
                self.assertEqual(now["result"], self.new[k]["result"])
                self.assertEqual(now["growth_for_follow_up"], "0")
            self.assertEqual(bool(now["gap"]), now["result"] == BLANK)
            if now["gap"] == "lower":
                self.assertGreater(
                    min(r["dose"] for r in self.data[k]), float(now["free_peak_max_uM"])
                )
            if now["gap"] == "blood":
                self.assertEqual(now["free_peak_max_uM"], "")
                self.assertFalse(self.previous[k]["first_passing_peak"])

    def test_units_and_rejections(self):
        example = dict(
            self.inputs[0],
            peak="123",
            units="ng/mL",
            mw="246",
            free_low="0.2",
            free_high="0.3",
            basis="estimate",
            binding_source="https://example.org",
        )
        for p, u in [(123, "ng/mL"), (0.123, "mg/L"), (0.123, "ug/mL"), (0.5, "uM")]:
            _, _, low, high, _ = exposure(dict(example, peak=p, units=u))
            self.assertAlmostEqual(low, 0.1)
            self.assertAlmostEqual(high, 0.15)
        for change in [
            {"mw": 0},
            {"basis": "ceiling"},
            {"peak": "inf"},
            {"free_low": 0.4},
            {"free_high": 1.01},
            {"binding_source": ""},
        ]:
            with self.assertRaises(ValueError):
                exposure(dict(example, **change))
        # One-sided sources are never used to claim a pass or a failure.
        for r in self.inputs:
            if r["basis"] == "ceiling":
                self.assertEqual(self.new[r["key"]]["result"], BLANK)
                self.assertEqual(exposure(r)[0], CEILING)

    def test_all_intervals(self):
        for k, refs in self.refs.items():
            data = sorted(self.data[k], key=lambda r: r["dose"])
            summary, rows = apply(self.previous[k], data, refs)
            self.assertEqual(
                summary["possible_results"], summary["pg_possible_results"]
            )
            if summary["result"] == resolve.MISS:
                self.assertEqual(summary["possible_results"], audit.RNA)
                self.assertEqual(summary["stress_results"], audit.RNA)
                self.assertEqual(summary["stress_pg"], audit.RNA)
            for x in rows:
                lo, hi = x["peak_min"], x["peak_max"]
                boundary = x["level_boundary"]
                start = max(lo, boundary)
                self.assertLessEqual(start, hi)
                top = max((t["dose"] for t in data if t["dose"] <= start), default=0)
                low = max((t["dose"] for t in data if 2 * t["dose"] <= top), default=0)
                self.assertEqual((x["high"] or 0, x["low"] or 0), (top, low))
                self.assertEqual(top, boundary)
            for _, source_id, a, b, _ in refs:
                for active, lo, hi in [(1, a, b), (0, a / 2, b * 2)]:
                    selected = [
                        r["level_boundary"]
                        for r in rows
                        if r["row"] == source_id and r["active"] == active
                    ]
                    cuts = {lo, hi}
                    for t in data:
                        if lo < t["dose"] <= hi:
                            cuts.update([t["dose"], math.nextafter(t["dose"], 0)])
                    wanted = {
                        max((t["dose"] for t in data if t["dose"] <= peak), default=0)
                        for peak in cuts
                    }
                    self.assertEqual(sorted(wanted), selected)

    def test_specific_formulations(self):
        by_name = {r["name"]: r for r in self.new.values()}
        if "eflornithine" in by_name:
            self.assertEqual(float(by_name["eflornithine"]["peak_max"]), 88)
            self.assertEqual(len(by_name["deferasirox"]["sources"].split("|")), 4)
            self.assertAlmostEqual(
                float(by_name["penicillin v"]["peak_max"]), 5700 * 0.23 / 350.396
            )
        if "topotecan" in by_name:
            self.assertAlmostEqual(
                float(by_name["topotecan"]["peak_max"]), 42.7 / 421.453
            )
        self.assertLess(float(by_name["mirdametinib"]["peak_max"]), 0.004)
        self.assertEqual(by_name["mirdametinib"]["result"], BLANK)


if __name__ == "__main__":
    unittest.main()
