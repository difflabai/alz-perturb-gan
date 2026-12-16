"""Check the full frozen registry funnel, identities, boundaries and every public decision."""

import itertools
import unittest
from argparse import Namespace
from collections import Counter

import registry
from exposure import (
    BASE,
    HERE,
    KINDS,
    build,
    check,
    convert,
    index,
    inputs,
    lab,
    resolve,
    verify,
)
from follow import common, evaluate, growth

NEW = {
    "copd": (
        {"azelaic acid", "clofarabine", "tryptophan"},
        23,
        13,
        169,
        360,
        117,
        7,
        45,
        42,
        159,
    ),
    "osteo": (
        {"avanafil", "doxapram", "nalbuphine"},
        13,
        6,
        160,
        168,
        115,
        6,
        39,
        23,
        153,
    ),
    "alz": (set(), 3, 2, 10, 183, 10, 0, 0, 34, 9),
}


class Evidence(unittest.TestCase):
    def test_index(self):
        rows = lab.read(HERE / "matches.csv")
        counts = index(HERE / "counts.csv")
        self.assertEqual(counts.keys(), index(HERE / "roster.csv").keys())
        self.assertEqual(len(counts), 104)
        self.assertEqual(len(rows), 1036)
        self.assertEqual(len({r["registry"] for r in rows}), 970)
        self.assertEqual(len({(r["key"], r["registry"]) for r in rows}), len(rows))
        self.assertEqual(
            Counter(r["key"] for r in rows),
            Counter({k: int(r["trials"]) for k, r in counts.items()}),
        )
        reviews = registry.selection()
        self.assertEqual(
            set(reviews),
            {
                (r["key"], r["registry"], int(j))
                for r in rows
                if r["reviewed_fields"]
                for j in r["reviewed_fields"].split("|")
            },
        )
        receipts = lab.read(HERE / "registry.csv")
        self.assertEqual(len(receipts), 53)
        self.assertEqual(len({r["registry"] for r in receipts}), 23)
        self.assertEqual(
            len([r for r in reviews.values() if r["reason"]]),
            sum(not r["class_number"] for r in reviews.values()),
        )
        self.assertEqual(len(lab.read(HERE / "literature.csv")), 53)
        self.assertEqual(len(index(HERE / "binding.csv")), 27)
        for r in receipts:
            match = reviews[(r["key"], r["registry"], int(r["outcome"]))]
            self.assertIn(r["class_number"], match["class_number"].split("|"))
            self.assertIn(
                str(int(r["arm_id"][2:]) + 1), match["arm_numbers"].split("|")
            )
            self.assertEqual(r["route"], match["route"])
            self.assertFalse(match["reason"])
            self.assertTrue(r["participants"].isdigit())
        self.assertEqual(
            {r["peak"] for r in receipts if r["registry"] == "NCT03642873"},
            {"1770", "1810"},
        )
        self.assertEqual(
            {r["peak"] for r in receipts if r["name"] == "daunorubicin"},
            {"275.3", "341.0"},
        )
        self.assertEqual(
            {r["name"] for r in receipts if r["units"] == "pg/mL"}, {"estriol"}
        )
        self.assertEqual(
            {r["name"] for r in receipts if r["units"] == "nM"}, {"ondansetron"}
        )

    def test_scale_and_identity(self):
        d = {
            "name": "a",
            "key": "A",
            "mw": "200",
            "basis": "ceiling",
            "free_low": "0",
            "free_high": "1",
            "binding_source": "",
            "second_binding_source": "",
        }
        r = {
            "name": "a",
            "key": "A",
            "source_id": "X",
            "url": "https://example.org",
            "participants": "2",
            "summary": "mean",
            "peak": "1",
            "units": "uM",
        }
        for label, amount in (
            ("nM", 1000),
            ("uM", 1),
            ("ng/mL", 200),
            ("pg/mL", 200000),
            ("ug/mL", 0.2),
        ):
            total, entry = convert(dict(r, units=label, peak=str(amount)), d)
            self.assertAlmostEqual(total, 1)
            self.assertAlmostEqual(entry[2], 0)
            self.assertAlmostEqual(entry[3], 1)
        for change in [
            {"free_low": "0.1"},
            {"free_high": "0.8"},
            {"mw": "nan"},
            {"key": "B"},
            {"basis": "estimate"},
        ]:
            with self.assertRaises(ValueError):
                convert(r, dict(d, **change))
        direct = dict(
            d,
            basis="direct",
            free_low="",
            free_high="",
            binding_source="https://example.org",
        )
        self.assertEqual(
            convert(dict(r, free_measured_uM=".75"), direct)[1][2:4], (0.75, 0.75)
        )
        with self.assertRaises(ValueError):
            convert(dict(r, free_measured_uM="2"), direct)

    def test_intervals(self):
        ident = {"name": "a", "key": "A"}
        data = [
            {"dose": d, "outcome": "fail", "pg": "fail", "growth": "clear"}
            for d in [0.5, 1, 3]
        ]
        plates = {0.5: 2, 1: 2, 3: 1}
        for value, kind, lo, hi, repeat in [
            (resolve.MISS, "estimate", 1, 3, "Other levels fell short"),
            (resolve.UNKNOWN, "ceiling", 0, 3, ""),
            (resolve.UNKNOWN, "estimate", 0.999, 3, ""),
            (resolve.MISS, "estimate", 1, 2, "Same levels"),
        ]:
            r, _ = check(data, ident, [(KINDS[kind], "x", lo, hi, True)], plates)
            self.assertEqual(r["result"], value)
            self.assertEqual(r["repeat_check"], repeat)
        data = [
            {
                "dose": d,
                "outcome": "pass" if d in (1, 3) else "fail",
                "pg": "fail",
                "growth": "clear",
            }
            for d in [0.5, 1, 3, 8]
        ]
        # A pass between two observed peaks must stop the analysis.
        with self.assertRaises(ValueError):
            check(
                data,
                ident,
                [
                    (KINDS["estimate"], "a", 1, 1, True),
                    (KINDS["estimate"], "b", 8, 8, True),
                ],
                {**plates, 8: 2},
            )

    def test_all_boundaries(self):
        verify()
        for name, expected in build().items():
            self.assertEqual((HERE / name).read_text(), expected)
        pending, groups = inputs(False)
        rows = index(HERE / "updates.csv")
        self.assertEqual(rows.keys(), groups.keys())
        self.assertEqual(set(pending), set(index(HERE / "inventory.csv")))
        data = resolve.profiles()
        for k, r in rows.items():
            ordered = sorted(data[k], key=lambda t: t["dose"])
            x = float(r["peak_min"])
            y = float(r["peak_max"])
            calls = set()
            # Independent enumeration including endpoints and midpoints
            pts = [x] + [t["dose"] for t in ordered if x < t["dose"] < y] + [y]
            for cut in [*pts, *[(a + b) / 2 for a, b in itertools.pairwise(pts)]]:
                allowed = [t for t in ordered if t["dose"] <= cut]
                partner = [v for v in allowed if v["dose"] <= allowed[-1]["dose"] / 2]
                if not allowed:
                    calls.add("no level")
                elif not partner:
                    calls.add("one level")
                elif any(t["outcome"] == "fail" for t in (allowed[-1], partner[-1])):
                    calls.add("RNA miss")
                else:
                    self.fail("Review other outcome")
            self.assertEqual(calls, set(r["possible_results"].split(" | ")))
            self.assertEqual(calls, set(r["pg_possible_results"].split(" | ")))
            self.assertEqual(calls == {"RNA miss"}, r["result"] == resolve.MISS)
            if r["source"] == "total upper bound":
                self.assertEqual(r["result"], resolve.UNKNOWN)
        if common.STUDY == "copd":
            subset = [
                r
                for r in lab.read(HERE / "windows.csv")
                if r["mode"] == "observed participant range"
            ]
            self.assertEqual(len(subset), 4)
            self.assertTrue(
                all(r["result"] == r["pg_result"] == "RNA miss" for r in subset)
            )
        for row in lab.read(HERE / "thresholds.csv"):
            if row["first_pair_uM"]:
                self.assertAlmostEqual(
                    float(row["fraction_for_pair"]) * float(row["total_uM"]),
                    float(row["first_pair_uM"]),
                )
            else:
                self.assertEqual(row["fraction_for_pair"], "")

    def test_planning(self):
        args = Namespace(check=True, combine=False, archive=None)
        evaluate(args, growth(args))
        grid = lab.read(HERE / "grid.csv")
        counts = {
            int(r["size"]): (int(r["covered"]), int(r["within_fourfold"]))
            for r in grid
            if r["example"] == "1" and r["check"] == "original"
        }
        self.assertEqual(counts[2], (93, 36))
        self.assertEqual(counts[5], (97, 82))
        self.assertTrue(all(v[0] < 97 for i, v in counts.items() if i < 5))
        options = [r for r in lab.read(HERE / "all_choices.csv") if r["choice"] == "1"]
        self.assertEqual(
            (
                len(options),
                len({r["key"] for r in options}),
                sum(int(r["missing"]) for r in options),
            ),
            (99, 65, 196),
        )
        self.assertEqual(len({(r["study"], r["key"]) for r in options}), len(options))
        for r in options:
            self.assertLessEqual(2 * float(r["low"]), float(r["high"]))
            self.assertLessEqual(float(r["high"]), float(r["peak_low"]))

    def test_release(self):
        changed, n, above, miss, open_n, same, other, more, plans, saved = NEW[
            common.STUDY
        ]
        old = index(BASE / "common_levels" / "current.csv")
        current = index(HERE / "current.csv")
        self.assertEqual(set(old), set(current))
        new = index(HERE / "updates.csv")
        self.assertEqual(n, len(new))
        self.assertEqual({k for k in old if old[k] != current[k]}, set(new))
        self.assertTrue(all(old[k]["gap"] == "blood" for k in new))
        self.assertEqual(
            {r["name"] for r in new.values() if r["result"] == "Fell short"}, changed
        )
        self.assertEqual(
            sum(r["priority"] == "all readings above range" for r in new.values()),
            above,
        )
        self.assertEqual(
            sum(r["result"] == resolve.MISS for r in current.values()), miss
        )
        self.assertEqual(
            sum(r["result"] == resolve.UNKNOWN for r in current.values()), open_n
        )
        self.assertEqual(
            sum(r["result"] == resolve.MIXED for r in current.values()),
            int(common.STUDY == "osteo"),
        )
        qa = index(HERE / "quality.csv")
        for k, r in current.items():
            self.assertEqual(r["result"], qa[k]["original"])
        self.assertEqual(
            Counter(
                r["repeat_check"] for r in qa.values() if r["original"] == resolve.MISS
            ),
            Counter(
                {
                    "Same levels": same,
                    "Other levels fell short": other,
                    "Needs more readings": more,
                }
            ),
        )
        self.assertEqual(same + other + more, miss)
        self.assertEqual(len(index(HERE / "measurements.csv")), plans)
        self.assertEqual(
            sum(
                int(p["lower_saved"])
                for p in lab.read(HERE / "pairs.csv")
                if p["first"] == "1" and p["verdict"] == resolve.MISS
            ),
            saved,
        )
        for local, public in [
            ("current", "decisions"),
            ("thresholds", "blood"),
            ("stages", "first-result"),
            ("quality", "repeats"),
            ("measurements", "measurements"),
            ("partial", "partial"),
        ]:
            self.assertEqual(
                (HERE / (local + ".csv")).read_bytes(),
                (BASE.parents[1] / "docs" / (public + ".csv")).read_bytes(),
            )
        site = (BASE.parents[1] / "docs" / "index.html").read_text()
        self.assertEqual(site.count('data-recent="1"'), len(new))
        self.assertIn('id="blood-data"', site)
        if common.STUDY != "alz":
            self.assertIn(f"{same + other} of {miss} medicines still fell short", site)


if __name__ == "__main__":
    unittest.main()
