"""Audit the public files, including design exclusions and incomplete evidence."""

import hashlib
import json
import unittest
from collections import defaultdict

from coverage_lists import build
from screen import BASE, HASH, load, menu
from summaries import match, num
from uncertainty import margin, run

SITE = json.loads((BASE / "story.json").read_text())["study"]
EXPECTED = {
    "copd": (258, 103, 89, 85, 28, 67, 40, 2),
    "osteo": (12, 4, 4, 3, 4, 12, 7, 1),
    "alz": (71, 42, 31, 28, 21, 55, 52, 0),
}


class Tests(unittest.TestCase):
    def test_snapshot(self):
        rs = load("index.csv.gz")
        n = {r["trial"] for r in rs}
        self.assertEqual(len(n), 7958)
        self.assertEqual(
            hashlib.sha256(("\n".join(sorted(n)) + "\n").encode()).hexdigest(), HASH
        )
        self.assertEqual(sum(int(x["adult"]) for x in rs), 7607)
        self.assertTrue(
            all(x["model"] != "PARALLEL" and x["duplicate"] == "0" for x in rs)
        )
        selected = {x["trial"] for x in rs if x["selected"] == "1"}
        self.assertEqual(selected, {x["trial"] for x in load("records.csv")})
        self.assertEqual(selected, {x["trial"] for x in load("arms.csv")})

    def test_extended(self):
        for disease, title in [
            ("copd", "6 minute walk"),
            ("osteo", "osteocalcin"),
            ("alz", "N-back task performance"),
        ]:
            block = {
                "outcomeMeasuresModule": {
                    "outcomeMeasures": [
                        {"type": "PRIMARY", "title": "Test result"},
                        {"type": "SECONDARY", "title": title},
                        {"type": "OTHER", "title": title},
                    ]
                }
            }
            self.assertEqual([r["position"] for r in menu(disease, block, False)], [2])
            self.assertEqual(
                [r["position"] for r in menu(disease, block, True)], [1, 2]
            )

    def test_assignment(self):
        f = load("frozen.csv")
        r = load("design.csv")
        p = load("pairs.csv")
        g = load("groups.csv")

        def keys(q):
            return [(x["trial"], x["key"], x["name"]) for x in q]

        self.assertEqual(sorted(keys(f)), sorted(keys(r)))
        self.assertEqual(sorted(keys(p)), sorted(keys(g)))
        self.assertEqual(
            sorted(keys(p)), sorted(keys(x for x in r if x["design_review"] == "check"))
        )
        selected = {
            (a["trial"], a["key"]): (a["primary_check"], a["endpoint"]) for a in r
        }
        self.assertTrue(
            all(
                selected[(x["trial"], x["key"])] == (x["position"], x["endpoint"])
                for x in p
            )
        )
        self.assertEqual(len(set(keys(f))), len(f))

    def test_measured_comparisons(self):
        n = defaultdict(list)
        for x in load("values.csv.gz"):
            n[x["trial"], x["position"]].append(x)
        g = {(x["trial"], x["key"]): x["pairs"] for x in load("groups.csv")}
        for v in load("pairs.csv"):
            ps = g[v["trial"], v["key"]].split("|")
            ok = "|".join(p for p in ps if p and match(p, n[v["trial"], v["position"]]))
            self.assertEqual(ok, v["matched"])
            self.assertEqual(bool(ok), v["numeric"] == "1")
            if "sequence" in v["note"].lower():
                self.assertFalse(ok)

    def test_single_measure(self):
        def item(code, **kw):
            return dict(
                {
                    "group": code,
                    "participants": "5",
                    "value": "0",
                    "n_category": "",
                    "n_class": "",
                    "class_title": "",
                    "category": "",
                    "class_index": "1",
                    "category_index": "1",
                },
                **kw,
            )

        for labels in [
            {"value": "NA"},
            {"n_class": "0"},
            {"class_index": "2"},
            {"category_index": "2"},
            {"participants": "0"},
            {"category": "Baseline"},
        ]:
            self.assertFalse(match("A-B", [item("A"), item("B", **labels)]))
        self.assertTrue(match("A-B", [item("A"), item("B", value="-2")]))
        self.assertFalse(num("NaN"))
        with self.assertRaises(ValueError):
            match("A-A", [item("A")])

    def test_totals(self):
        p = load("pairs.csv")
        m = [x for x in p if x["numeric"] == "1"]
        c = {x["group"]: x for x in load("coverage.csv")}
        self.assertEqual(
            (
                len(load("frozen.csv")),
                len(p),
                len(m),
                len({x["trial"] for x in m}),
                len({x["key"] for x in m}),
                int(c["All"]["combined"]),
                int(c["Too little data"]["combined"]),
                int(c["Too little data"]["first_population"]),
            ),
            EXPECTED[SITE],
        )
        self.assertEqual(c["Any list"]["first_population"], "0")
        self.assertEqual(len(c), 38)
        for x in c.values():
            self.assertEqual(int(x["earlier"]) + int(x["first"]), int(x["combined"]))
            self.assertLessEqual(int(x["combined"]), int(x["n"]))
        build(True)

    def test_no_duplicate_ids(self):
        for x in load("medicines.csv"):
            a, b, c = [
                set(x[k + "_ids"].split("|")) - {""}
                for k in ("earlier", "matched", "combined")
            ]
            self.assertFalse(a & b)
            self.assertEqual(a | b, c)
            self.assertEqual(int(x["combined"]), len(c))

    def test_unknown_correlation(self):
        m = [margin(3, 2, 14, 14, rho) for rho in (-1, 0, 0.5, 1)]
        self.assertEqual(m, sorted(m, reverse=True))
        with self.assertRaises(ValueError):
            margin(1, 1, 15, 14, 0)
        with self.assertRaises(ValueError):
            margin(1, 1, 14, 14, 1.1)
        run(True)

    def test_participants(self):
        keys = {
            "copd": ("NCT03651895", 14, 3),
            "osteo": ("NCT04233112", 27, 19),
            "alz": ("NCT01965756", 20, 20),
        }
        n, a, b = keys[SITE]
        flow = [x for x in load("flow.csv.gz") if x["trial"] == n]
        last = max(int(x["period"]) for x in flow)
        for pos, t, size in [(1, "STARTED", a), (last, "COMPLETED", b)]:
            self.assertEqual(
                sum(
                    int(x["n"])
                    for x in flow
                    if int(x["period"]) == pos and x["stage"] == t
                ),
                size,
            )
        if SITE == "osteo":
            self.assertEqual(
                sum(
                    int(x["participants"])
                    for x in load("values.csv.gz")
                    if x["trial"] == n
                ),
                18,
            )
        if SITE == "alz":
            self.assertEqual(
                [x["matched"] for x in load("pairs.csv") if x["trial"] == n], [""]
            )

    def test_population(self):
        p = [
            r
            for r in load("pairs.csv")
            if r["numeric"] == "1" and r["population"] != "other population"
        ]
        self.assertEqual(
            len({x["trial"] for x in p}), {"copd": 30, "osteo": 2, "alz": 2}[SITE]
        )
        if SITE == "copd":
            self.assertEqual(
                sum(x["population"] == "COPD, smoking in eligibility" for x in p), 25
            )
            self.assertNotIn("telmisartan", [x["name"] for x in p])
        if SITE == "alz":
            self.assertNotIn("NCT02051335", [x["trial"] for x in p])
        if SITE == "osteo":
            self.assertEqual({x["name"] for x in p}, {"melatonin", "raloxifene"})


if __name__ == "__main__":
    unittest.main()
