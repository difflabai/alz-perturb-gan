"""Regression tests for the trial completion check. No training or network access."""

import math
import unittest
from collections import Counter

import numpy as np

from iteration_scope import local_imports, require_local

with local_imports():
    import completion_audit as audit
    import completion_data as data
    import completion_fit as fit
    import completion_tables as tables
    import completion_transfer as transfer
    from completion_source import STUDY
require_local(audit, data, fit, tables, transfer)
TRIALS, KNOWN, ADDED, GROUPS, PAIRS, LARGE, NEW, CLEAR = {
    "copd": (103, 79, 2, 28, 59, 5, 1, 0),
    "osteo": (25, 18, 2, 7, 7, 2, 1, 0),
    "alz": (92, 72, 1, 39, 55, 31, 12, 7),
}[STUDY]


class Flow(unittest.TestCase):
    def test_exit_definitions(self):
        pop = {"STARTED": (100, 100), "COMPLETED": (90, 100), "NOT COMPLETED": (10, 0)}
        reasons = {
            "Adverse Event, non-fatal": (2, 0),
            "Death": (3, 0),
            "Withdrawal by Subject": (5, 0),
        }
        self.assertEqual(data.exit_counts(pop, reasons)[0], (2, 0))
        self.assertEqual(data.exit_counts(pop, {"Death": (10, 0)})[0], ("", 0))
        self.assertEqual(data.exit_counts(pop, {})[0], ("", 0))
        self.assertEqual(
            data.exit_counts(
                dict(pop, COMPLETED=(100, 100), **{"NOT COMPLETED": (0, 0)}), {}
            )[0],
            (0, 0),
        )
        zero = {"STARTED": (0, 100), "COMPLETED": (0, 100), "NOT COMPLETED": (0, 0)}
        self.assertEqual(data.exit_counts(zero, {})[0], ("", ""))
        with self.assertRaises(ValueError):
            data.exit_counts(pop, {"Adverse Event": (11, 0)})
        with self.assertRaises(ValueError):
            data.exit_counts(dict(pop, COMPLETED=(82, 100)), {})

    def test_missing_group_is_not_zero(self):
        item = {
            "type": "Death",
            "reasons": [
                {"groupId": "a", "numSubjects": "2"},
                {"groupId": "b", "numSubjects": "0"},
            ],
        }
        self.assertEqual(data.paired([item], "reasons", ["b", "a"]), {"Death": (0, 2)})
        for items, keys in (
            ([item, item], ["a", "b"]),
            ([item], ["b", "c"]),
            ([dict(item, reasons=item["reasons"] * 2)], ["a", "b"]),
        ):
            with self.assertRaises(ValueError):
                data.paired(items, "reasons", keys)

    def test_exclusion(self):
        row = {"first": "", "comparison": "", "period": "0", "note": "Open extension"}
        self.assertEqual(data.extract({}, row, {})[-2], "Unmatched comparison")
        for change in (
            {"note": ""},
            {"first": "FG0"},
            {"first": "FG1", "comparison": "FG1", "period": "1"},
        ):
            with self.assertRaises(ValueError):
                data.extract({}, row | change, {})

    def test_direction(self):
        vals = data.interval(118, 147, 2157, 2143)
        np.testing.assert_allclose(
            vals, [-1.38898173, -2.83818271, 0.05109527], atol=0.000001
        )
        d, lo, hi = vals
        np.testing.assert_allclose(data.interval(147, 118, 2143, 2157), [-d, -hi, -lo])
        self.assertLess(data.interval(0, 0, 25, 25)[1], 0)
        for k, n in [(-1, 1), (1, 0), (2, 1), (0.5, 5)]:
            with self.assertRaises(ValueError):
                data.wilson(k, n)

    def test_head_to_head(self):
        p = {"side": "right"}
        r = {
            "outcome": "fail",
            "winner": "right",
            "ae_per_100": "-3",
            "ae_lower": "-5",
            "ae_upper": "-2",
        }
        self.assertEqual(audit.direction(r, "right"), (3, 2, 5))
        self.assertEqual(audit.grade(p, r, "registry", 2)["combined"], "miss")
        self.assertEqual(audit.grade(p, r, "registry", 5)["combined"], "unresolved")
        self.assertEqual(audit.grade(p, r, "registry", 6)["combined"], "met both")
        self.assertEqual(
            audit.grade(p, dict(r, ae_lower=""), "registry", 6)["combined"],
            "unresolved",
        )
        with self.assertRaises(ValueError):
            audit.direction(r, "unknown")


class Publication(unittest.TestCase):
    def test_index(self):
        ledger = tables.compile_index()
        self.assertEqual(len(ledger), TRIALS)
        self.assertEqual(len(tables.read("review_queue")), TRIALS)
        reg = tables.read("outcomes")
        self.assertEqual(sum(r["ae_per_100"] != "" for r in reg), KNOWN)
        self.assertEqual(
            sum(r["source"] != r["registry"] for r in ledger.values()), ADDED
        )
        observed = [v for v in ledger.values() if v["ae_per_100"] != ""]
        self.assertEqual(len(observed), KNOWN + ADDED)
        self.assertEqual(sum(float(r["ae_per_100"]) >= 2 for r in observed), LARGE)
        self.assertEqual(sum(float(r["ae_lower"]) >= 2 for r in observed), CLEAR)
        self.assertEqual(sum(r["new_alert"] == "yes" for r in observed), NEW)
        self.assertTrue(
            all(
                r["new_alert"] == "unknown"
                for r in ledger.values()
                if r["ae_per_100"] == ""
            )
        )
        for r in reg:
            self.assertIn(r["trial"], ledger)
            for k in ("serious", "deaths", "ae", "all"):
                if r[k + "_per_100"] == "":
                    continue
                a, b = ["active", "control"]
                value = k + "_" if k != "all" else "left_"
                base = "started_" if k in ("ae", "all") else k + "_n_"
                diff = 100 * (
                    int(r[value + a]) / int(r[base + a])
                    - int(r[value + b]) / int(r[base + b])
                )
                self.assertAlmostEqual(diff, float(r[k + "_per_100"]))

    def test_same_group_sizes(self):
        d = {r["trial"]: r for r in tables.read("outcomes")}
        x = {
            r["trial"]
            for r in tables.read("pairs")
            if all(
                d[r["trial"]]["started_" + side] == d[r["trial"]]["serious_n_" + side]
                for side in ("active", "control")
            )
        }
        self.assertEqual(len(x), {"copd": 33, "osteo": 4, "alz": 21}[STUDY])
        by_method = {
            r["method"]: r for r in tables.read("errors") if r["scope"] == "full"
        }
        for row in tables.read("group_sizes"):
            if row["scope"] == "Same group sizes":
                self.assertEqual(set(row["ids"].split("|")), x)
            if row["scope"] == "All":
                self.assertAlmostEqual(
                    float(row["mae"]), float(by_method[row["method"]]["mae"])
                )

    def test_tables(self):
        tables.run(True)
        all_rows = tables.read("screen")
        for c in tables.read("coverage"):
            if c["measure"] == "Estimate":
                (r,) = [
                    r
                    for r in all_rows
                    if r["scope"] == c["scope"]
                    and r["threshold"] == c["threshold"]
                    and r["rule"] == "review"
                ]
                self.assertEqual(
                    (c["missed_trials"], c["large"], c["with_counts"]),
                    (r["missed_trials"], r["above"], r["eligible"]),
                )
        for row in tables.read("chart"):
            self.assertIn(
                row["trial"],
                row["source"]
                if row["source"].startswith("https://clinicaltrials.gov/")
                else {
                    r["trial"]
                    for r in tables.read("published")
                    if r["url"] == row["source"]
                },
            )


class Estimate(unittest.TestCase):
    def test_disjoint_folds(self):
        t = fit.panel()
        self.assertEqual((len(t), t.key.nunique()), (PAIRS, GROUPS))
        self.assertEqual(len(fit.tasks()), 48)
        for size in ("full", "half"):
            coverage = Counter()
            for i in range(4):
                block = size + "-" + str(i)
                a, q, b, _, _, w = fit.training(block)
                self.assertNotIn("y", q.columns)
                self.assertEqual(list(q.columns), fit.KEYS)
                for col in ("trial", "drug", "key"):
                    self.assertFalse(set(a[col]) & set(q[col]))
                coverage.update(q.trial)
                for total in b.assign(w=w).groupby("key").w.sum():
                    self.assertAlmostEqual(total, 1 / a.key.nunique())
                if size == "half":
                    full, held = fit.folds(t, f"full-{i}")
                    self.assertEqual(set(q.trial), set(held.trial))
                    self.assertEqual(a.key.nunique(), math.ceil(full.key.nunique() / 2))
            self.assertEqual(coverage, Counter(t.trial))

    def test_added_counts(self):
        t = fit.panel()
        added = transfer.targets()
        self.assertEqual(len(added), ADDED)
        queries = added[fit.KEYS]
        with self.assertRaises(ValueError):
            list(transfer.queries(t, added))
        with self.assertRaises(ValueError):
            list(transfer.queries(t, t[fit.KEYS]))
        seen = Counter()
        for block, q in transfer.queries(t, queries):
            a, _ = fit.folds(t, block)
            self.assertFalse(set(a.key) & set(q.key))
            seen.update(q.trial)
        self.assertEqual(
            seen,
            {r.trial: (1 if r.key in set(t.key) else 4) for r in queries.itertuples()},
        )
        for r in tables.read("extra_check"):
            self.assertAlmostEqual(
                float(r["y"]), float(tables.compile_index()[r["trial"]]["ae_per_100"])
            )

    def test_errors_are_drug_weighted(self):
        _, runs, _ = fit.locked()
        self.assertEqual(len(runs), 144)
        scores = tables.read("graded")
        for size in ("half", "full"):
            used = [r for r in scores if r["size"] == size]
            self.assertEqual(len(used), PAIRS)
            groups = Counter(r["key"] for r in used)
            for s in tables.read("errors"):
                if s["scope"] != size:
                    continue
                key = s["method"]
                err = (
                    sum(
                        abs(float(r["y"]) - float(r[key])) / groups[r["key"]]
                        for r in used
                    )
                    / GROUPS
                )
                self.assertAlmostEqual(err, float(s["mae"]))
                self.assertEqual(
                    sum(float(r[key]) < 2 <= float(r["y"]) for r in used),
                    int(s["missed_two"]),
                )
                self.assertEqual(
                    sum(float(r["y"]) < 2 <= float(r[key]) for r in used),
                    int(s["false_two"]),
                )
