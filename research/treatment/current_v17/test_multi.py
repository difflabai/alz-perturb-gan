"""Offline regression tests using the pinned drug lists, assays and trial checks."""

import csv
import hashlib
import json
import unittest
from pathlib import Path

import multi_plot as plot

BASE = Path(__file__).resolve().parent
OUT = BASE / "multi"
D = json.loads((BASE.parent / "repurpose/freeze.json").read_text())["study"]
SIZES = {
    "copd": (58, 123, 22, 17, 28, 17),
    "osteo": (9, 16, 4, 2, 8, 4),
    "alz": (25, 54, 24, 15, 34, 10),
}


def read(name):
    with (OUT / (name + ".csv")).open() as f:
        return list(csv.DictReader(f))


def distinct(t, k):
    lookup = {r[k]: r for r in t}
    if len(lookup) != len(t):
        raise ValueError("Duplicate " + k)
    return lookup


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class TestAdditionalTrials(unittest.TestCase):
    def test_lock_and_inference(self):
        for k, h in json.loads((OUT / "lock.json").read_text()).items():
            self.assertEqual(digest(BASE.parents[1] / k), h, k)
        for k, h in json.loads((OUT / "inputs.json").read_text()).items():
            self.assertEqual(digest(BASE / k), h, k)
        run = json.loads((OUT / "first/run.json").read_text())
        self.assertEqual(run["code"], digest(BASE / "multi_first.py"))
        self.assertEqual(run["input"], digest(OUT / "prompts.json"))
        self.assertEqual(run["stats"], digest(OUT / "first/stats.csv"))
        rows = read("first/stats")
        self.assertEqual(len(rows), 4 * (SIZES[D][3] + 1))
        self.assertEqual(len({r["prompt_hash"] for r in rows}), len(rows))
        angles = [float(r["direct_cosine"]) for r in rows if r["direct_cosine"]]
        self.assertEqual(len(angles), 8)
        self.assertGreaterEqual(min(angles), 0.97)
        self.assertTrue(all(0 < float(r["covered"]) <= 1 for r in rows))

    def test_unique_control_and_eligibility(self):
        reviewed = distinct(read("trials"), "trial")
        arms = read("all_arms")
        self.assertEqual((len(reviewed), len(arms)), SIZES[D][:2])
        screen = {r["trial"]: r for r in read("screen") if r["status"] != "exclude"}
        for name in ["eligibility", "context_hashes", "results_hashes"]:
            self.assertEqual(set(screen), set(distinct(read(name), "trial")))
        self.assertEqual(set(screen), set(reviewed))
        with (BASE.parent / "trial_effects/screen.csv").open() as f:
            prior = {u["trial"] for u in csv.DictReader(f) if u["status"] == "selected"}
        self.assertFalse(set(reviewed) & prior)
        self.assertEqual(
            len({(a["trial"], a["active_group"]) for a in arms}), len(arms)
        )
        for n, x in reviewed.items():
            g = [a for a in arms if a["trial"] == n]
            self.assertEqual(
                {(a["placebo_group"], a["placebo_value"], a["placebo_n"]) for a in g},
                {(x["placebo_group"], x["placebo_value"], x["placebo_n"])},
            )
            self.assertTrue(all(a["active_group"] != a["placebo_group"] for a in g))
            if x["amount_map"] == "ambiguous":
                self.assertEqual(x["outcome"], "unknown")
                self.assertFalse(x["active_group"])
                self.assertEqual({a["outcome"] for a in g}, {"fail"})
            else:
                self.assertEqual(x["protocol_active"], screen[n]["first"])
                self.assertEqual(x["active_group"], g[0]["active_group"])
                self.assertEqual(x["outcome"], g[0]["outcome"])
                self.assertEqual(sum(a["first_eligible"] == "True" for a in g), 1)
            self.assertEqual(
                int(x["outcome_index"]) + 1, int(screen[n]["primary_ordinal"])
            )
        joined = distinct(read("combined"), "trial")
        self.assertEqual(
            set(joined), prior | {n for n in screen if screen[n]["status"] != "support"}
        )
        self.assertEqual(len({x["parent"] for x in joined.values()}), SIZES[D][4])
        pairs = read("repeats")
        self.assertEqual(len(pairs), SIZES[D][5])
        for r in pairs:
            ordered = sorted(
                (
                    x
                    for x in joined.values()
                    if x["parent"] == r["parent"] and x["family"] == r["family"]
                ),
                key=lambda x: (-int(x["enrolled"]), x["trial"]),
            )
            self.assertEqual(
                [r["largest"], r["next"]], [s["trial"] for s in ordered[:2]]
            )

    def test_exceptions(self):
        t = distinct(read("trials"), "trial")
        self.assertEqual(sum(r["status"] == "rank" for r in t.values()), SIZES[D][2])
        for n, (active, control, outcome) in {
            "copd": {
                "00949975": ("2", "3", "fail"),
                "01387230": ("2", "0", "pass"),
                "04701983": ("2", "0", "pass"),
                "02155660": ("", "3", "unknown"),
                "02040792": ("1", "0", "fail"),
            },
            "osteo": {
                "00306189": ("3", "0", "pass"),
                "00718861": ("0", "1", "fail"),
                "01992159": ("1", "0", "unknown"),
                "00112437": ("1", "0", "fail"),
            },
            "alz": {
                "00348140": ("1", "0", "fail"),
                "00423085": ("1", "0", "fail"),
                "01767311": ("1", "0", "unknown"),
                "03367403": ("0", "1", "pass"),
                "02240693": ("", "5", "unknown"),
            },
        }[D].items():
            record = t["NCT" + n]
            self.assertEqual(
                (record["active_group"], record["placebo_group"], record["outcome"]),
                (active, control, outcome),
            )

    def test_scores(self):
        outcomes = distinct(read("trials"), "trial")
        tally = json.loads((OUT / "decision.json").read_text())
        for i, panel in enumerate(["target", "molecule"]):
            root = BASE.parents[1] / "rounds" / ("2026-12-20-more-" + panel)
            picks = json.loads((root / "picks.json").read_text())
            with (root / "outcomes.csv").open() as f:
                known = distinct(list(csv.DictReader(f)), "id")
            self.assertEqual(len(known), SIZES[D][2 + i])
            self.assertFalse(tally[panel]["eligible"])
            entries = [x for x in read("credits") if x["panel"] == panel]
            rows = [
                x
                for x in read("results")
                if x["scope"] == "all" and x["panel"] == panel
            ]
            self.assertEqual(len(rows), len(picks))
            for row in rows:
                all_drugs = [x for x in entries if x["method"] == row["method"]]
                order = sorted(
                    all_drugs, key=lambda x: (-float(x["score"]), x["parent"])
                )
                slots = int(row["slots"])
                self.assertIn(
                    [x["parent"] for x in order[:slots]], list(picks.values())
                )
                self.assertEqual(
                    [int(x["selected"]) for x in order],
                    [1] * slots + [0] * (len(order) - slots),
                )
                self.assertAlmostEqual(
                    sum(float(x["tie_weight"]) for x in order), slots
                )
                for x in order:
                    self.assertEqual(x["outcome"], outcomes[x["trial"]]["outcome"])
                    self.assertEqual(x["outcome"], known[x["parent"]]["outcome"])
                for col, label in [
                    ("hits", "pass"),
                    ("unknown", "unknown"),
                    ("misses", "fail"),
                ]:
                    self.assertEqual(
                        float(row[col]),
                        sum(x["outcome"] == label for x in order[:slots]),
                    )
                self.assertLessEqual(float(row["lower_gain"]), float(row["gain"]))
                self.assertGreaterEqual(float(row["upper_gain"]), float(row["gain"]))
        plot.run(True)


if __name__ == "__main__":
    unittest.main()
