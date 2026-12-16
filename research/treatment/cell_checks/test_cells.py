"""Check the frozen drug joins, assay decisions, and static web output."""

import unittest
from collections import Counter

from link_cells import call, flag, nearest, peaks, within
from measured import formation
from register import HERE, STUDY, e, maps, path, selections


def read(f):
    return e.rows(HERE / f)


class TestComparison(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.src, cls.current, cls.outer, _ = maps()
        cls.cells = read("cells.csv")
        cls.links = read("comparison.csv")
        cls.lookup = e.index(read("lookup.csv"))
        cls.panels, cls.lists = selections(True)

    def test_parent(self):
        registry = read("mapping.csv")
        valid = {r["key"] for r in registry if r["status"] == "matched"}
        self.assertEqual(valid, {r["key"] for r in self.links})
        self.assertEqual(len(valid), {"copd": 468, "osteo": 35, "alz": 269}[STUDY])
        self.assertEqual({r["key"] for r in self.cells}, valid)
        for r in self.cells:
            record = self.src[r["key"]]
            self.assertEqual(record["inchikey"], r["inchikey"])
            self.assertEqual(record["name"], r["name"])
            self.assertFalse(record["hold"])
        self.assertEqual(set(self.lookup), valid & self.current.keys())

    def test_pairs(self):
        key = ["key", "panel", "dose_uM"]
        a = e.index(self.links, key)
        for r in self.cells:
            m = a.pop(tuple(r[k] for k in key))
            for k in ("name", "outcome", "warning", "group", "role"):
                self.assertEqual(m[k], r[k])
            if r["outcome"] == "pass":
                self.assertNotEqual(m["within_high"], "1")
            if m["nearest"]:
                d, x = float(m["dose_uM"]), float(m["nearest"])
                self.assertLessEqual(max(x / d, d / x), 1.25)
                self.assertEqual(x == d, flag(m["exact"]))
                self.assertEqual(int(m["plates"]) > 1, m["split"] != "")
                if m["outcome"] == "pass":
                    self.assertEqual(m["average"], "0")
            if m["repeat_level"]:
                self.assertGreaterEqual(int(m["repeated_plates"]), 2)
                self.assertEqual(
                    m["repeat_level"] != m["nearest"], flag(m["different_level"])
                )
            if m["ceiling_only"]:
                self.assertFalse(m["within_low"] or m["within_high"])
        self.assertFalse(a)

    def test_coverage(self):
        c = Counter()
        for k, r in self.lookup.items():
            c["linked"] += 1
            self.assertIn(k, self.current)
            self.assertEqual(self.current[k]["result"], r["original"])
            self.assertEqual(r["signal_in_range"], "0")
            c["signals"] += int(r["signal"])
            if r["gap"] == "1":
                c["gaps"] += 1
                c["within"] += int(r["in_range"])
                c["signals_in_gaps"] += int(r["signal"])
        self.assertEqual(
            tuple(
                c[k] for k in ("linked", "signals", "gaps", "within", "signals_in_gaps")
            ),
            {
                "copd": (306, 5, 200, 14, 4),
                "osteo": (9, 2, 2, 0, 0),
                "alz": (148, 5, 143, 18, 5),
            }[STUDY],
        )

    def test_levels(self):
        levels = {0.8: {"plates": 1}, 1.25: {"plates": 2}}
        self.assertEqual(nearest(levels, 1), 0.8)
        self.assertEqual(nearest(levels, 1, True), 1.25)
        self.assertIsNone(nearest(levels, 1.6))
        self.assertIsNone(nearest(levels, None))
        self.assertEqual(call(0.12, 0.14, 0.15, 0.08, 0.11, 4), (True, True, False))
        self.assertEqual(call(0.1, 0.1, None, 0.1, 0.1, 1), (False, None, None))
        self.assertEqual(within(0.8, 0.8), True)
        self.assertIsNone(within(0.8, None))
        self.assertEqual(
            peaks({}, {"x": {"main_peak": ".5", "alternative_peak": ".4"}}, "x")[:2],
            (0.4, 0.5),
        )

    def test_marker(self):
        self.assertFalse(formation(3.5, 1.17, 0.75))
        self.assertTrue(formation(1, 0.8, 0.8))
        self.assertIsNone(formation(None, 0.9, 1))
        self.assertFalse(formation(None, 0.5, 1))

    def test_counts(self):
        for c in read("counts.csv"):
            rows = [
                r
                for r in self.links
                if c["panel"] == r["panel"]
                and (not c["dose"] or r["dose_uM"] == c["dose"])
            ]
            g = c["group"]
            rows = [
                r
                for r in rows
                if g == "all"
                or (g == "listed" and r["listed"] == "1")
                or (g == "outside" and r["listed"] == "0")
                or (g == "gaps" and r["lab_decision"] == "Too little data")
            ]
            self.assertEqual(int(c["drugs"]), len({r["key"] for r in rows}))
            self.assertEqual(
                int(c["passed"]), sum(r["outcome"] == "pass" for r in rows)
            )
            self.assertEqual(int(c["pass_in_range"]), 0)
            self.assertEqual(
                int(c["within_low"]), sum(r["within_low"] == "1" for r in rows)
            )
            self.assertEqual(int(c["warnings"]), sum(r["warning"] == "1" for r in rows))

    def test_assay_specific(self):
        if STUDY == "copd":
            high = [
                r
                for r in self.cells
                if r["panel"] == "Prestwick" and r["outcome"] == "pass"
            ]
            self.assertEqual(len(high), 5)
            self.assertEqual(sum(r["repurchase"] == "1" for r in high), 3)
            self.assertEqual(
                [r["name"] for r in high if r["sphere_area"] == "1"], ["leflunomide"]
            )
            self.assertNotIn("Cefotetan", {r["source_name"] for r in self.cells})
            self.assertEqual(len(read("donors.csv")), 1277)
        if STUDY == "osteo":
            a = {r["name"]: r for r in self.cells if r["panel"] == "Epigenetic"}
            self.assertEqual(len(read("doses.csv")), 20)
            self.assertEqual(a["azacitidine"]["dose_uM"], "")
            self.assertEqual(a["decitabine"]["dose_uM"], "2.5")
            self.assertEqual(a["gemcitabine"]["possible_high"], "fail")
            self.assertEqual(a["gemcitabine"]["dose_uM"], "0.07")
            self.assertEqual(a["valproic acid"]["alp"], "")
            self.assertEqual(sum(bool(r["dose_uM"]) for r in a.values()), 5)
        if STUDY == "alz":

            def group(p):
                return {r["key"]: r for r in self.cells if r["panel"] == p}

            a, t = group("Amyloid"), group("Tau")
            shared = a.keys() & t.keys()
            self.assertEqual(len(shared), 175)
            self.assertFalse(
                any(a[k]["outcome"] == t[k]["outcome"] == "pass" for k in shared)
            )
            self.assertEqual(
                [r["retests"] for r in a.values() if r["outcome"] == "pass"], ["0"]
            )
            self.assertEqual(
                Counter(r["outcome"] for r in group("Glia").values()),
                Counter({"pass": 2, "unknown": 1, "fail": 28}),
            )

    def test_competition(self):
        self.assertEqual(len(self.lists), {"copd": 1, "osteo": 0, "alz": 2}[STUDY])
        for p, choices in self.lists.items():
            outcomes = e.index(e.rows(path(p) / "outcomes.csv"), ("id",))
            self.assertEqual(outcomes.keys(), self.panels[p])
            self.assertEqual(len(choices), 33)
            for r in read("methods.csv"):
                if r["panel"] != p:
                    continue
                ten = choices[r["method"]]
                self.assertEqual(len(set(ten)), 10)
                self.assertEqual(
                    int(r["hits"]), sum(outcomes[k]["outcome"] == "pass" for k in ten)
                )
                self.assertEqual(
                    int(r["hits"]) + int(r["misses"]) + int(r["unknown"]), 10
                )
                self.assertEqual(int(r["pass_in_range"]), 0)
        if self.lists:
            rows = read("differences.csv")
            self.assertEqual(len(rows), 64 * len(self.lists))
            self.assertTrue(
                all(float(r["holm"]) >= float(r["swap_observed"]) for r in rows)
            )

    def test_lookup_joins(self):
        for k, r in self.lookup.items():
            part = [s for s in self.links if s["key"] == k]
            self.assertEqual(
                flag(r["signal"]), any(s["outcome"] == "pass" for s in part)
            )
            self.assertEqual(
                flag(r["warning_in_range"]),
                any(s["warning"] == "1" and s["within_low"] == "1" for s in part),
            )
            self.assertEqual(
                flag(r["in_range"]), any(s["within_low"] == "1" for s in part)
            )
            self.assertNotIn("None", r["note"])

    def test_site(self):
        root = HERE.parents[2] / "docs"
        t = (root / "index.html").read_text()
        self.assertEqual(t.count('id="cell-results"'), 1)
        self.assertEqual(t.count('id="cell-checks"'), 1)
        self.assertEqual(t.count('data-celltested="1"'), len(self.lookup))
        self.assertEqual(
            t.count('data-cellfit="1"'),
            sum(int(r["gap"]) * int(r["in_range"]) for r in self.lookup.values()),
        )
        self.assertEqual(
            t.count('data-cellsignal="1"'),
            sum(int(r["signal"]) for r in self.lookup.values()),
        )
        for a, b in (
            ("lookup", "results"),
            ("cells", "tests"),
            ("comparison", "links"),
        ):
            self.assertEqual(
                (root / ("cell-" + b + ".csv")).read_bytes(),
                (HERE / (a + ".csv")).read_bytes(),
            )


if __name__ == "__main__":
    unittest.main()
