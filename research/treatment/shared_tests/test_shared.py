"""Checks on the rankings, measurements, fixed endpoints and plan."""

import itertools
import json
import unittest

import numpy as np

import coverage_plan as plan
import eligibility as e
import models
import responses as lab


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ranks, cls.wider, cls.old, cls.pools, cls.lists = e.lock(True)
        cls.table = e.index(e.rows("shared_tests/tests.csv"), ("scope", "key"))
        cls.primary = {
            k: int(r["pass"]) for (q, k), r in cls.table.items() if q == e.MAIN
        }

    def test_no_held_drug_and_exact_pools(self):
        z = e.index(e.rows("shared_tests/eligible.csv"))
        self.assertEqual(set(z), set(self.ranks))
        self.assertEqual(
            {k for k, r in z.items() if not r["excluded_at_10"]}, set(self.primary)
        )
        self.assertEqual(
            len(self.primary), {"copd": 428, "osteo": 158, "alz": 169}[e.STUDY]
        )
        self.assertEqual(
            len(self.pools[e.BLOOD]), {"copd": 85, "osteo": 62, "alz": 8}[e.STUDY]
        )
        self.assertTrue(all(int(z[k]["plates_at_10"]) >= 2 for k in self.primary))
        self.assertTrue(all(self.wider[k]["family"] == z[k]["family"] for k in z))

    def test_budget_and_results(self):
        for q, group in self.lists.items():
            if len(self.pools[q]) < 10:
                self.assertEqual(group, {})
                continue
            self.assertEqual(len(group), 33)
            for m, picks in group.items():
                self.assertEqual(len(set(picks)), 10)
                self.assertEqual(
                    picks,
                    sorted(self.pools[q], key=lambda k: (-float(self.ranks[k][m]), k))[
                        :10
                    ],
                )
                self.assertTrue(
                    all(self.table[q, k]["pass"] in ("0", "1") for k in picks)
                )
        self.assertEqual(
            self.lists[e.MAIN], json.loads((e.ROUND / "picks.json").read_text())
        )
        rec = e.index(e.rows(e.ROUND / "outcomes.csv"), ("id",))
        self.assertEqual(
            {k: r["outcome"] for k, r in rec.items()},
            {k: ("pass" if v else "fail") for k, v in self.primary.items()},
        )
        self.assertEqual(
            sum(self.primary.values()), {"copd": 4, "osteo": 11, "alz": 2}[e.STUDY]
        )

    def test_do_not_skip_single_or_move_up(self):
        q = e.choices({10: 3, 5: 1, 2: 3, 1: 3, 0.8: 4}, 7)
        self.assertEqual(q[e.BLOOD], ())
        self.assertEqual(q[e.SINGLE], (5, 2))
        self.assertEqual(q[e.JOINT], (10, 1))
        self.assertEqual(e.in_range({1: 10, 0.6: 4}, 1), ())
        self.assertEqual(e.in_range({1: 10, 0.6: 4}, ""), ())
        self.assertEqual(e.choices({10: 1, 1: 3}, "10")[e.JOINT], ())
        self.assertEqual(e.choices({10: 3, 0.8: 3, 1.25: 3}, "")[e.JOINT], (10, 0.8))

    def test_plate_split(self):
        levels = {
            (x["key"], float(x["level_uM"])): x
            for x in e.rows("shared_tests/measurements.csv")
        }
        for (q, k), r in self.table.items():
            ds = self.pools[q][k]
            a = [levels[k, d] for d in ds]
            self.assertEqual(r["growth"], lab.growth([z["growth"] for z in a]))
            if q in (e.BLOOD, e.SINGLE):
                self.assertGreaterEqual(float(r["free_min_uM"]), ds[0])
                self.assertLessEqual(2 * ds[1], ds[0])
            for z in a:
                self.assertNotIn(z["first_plate"], z["other_plates"].split("|"))
                self.assertEqual(
                    len(set(filter(None, z["other_plates"].split("|")))) + 1,
                    int(z["plates"]),
                )
            for field, prefix in [("pass", ""), ("pg_pass", "pg_")]:
                components = ["all"] if q == e.SINGLE else ["first", "others"]
                self.assertEqual(
                    int(r[field]),
                    int(
                        all(
                            float(z[prefix + c]) > float(z[prefix + "cut"])
                            for z in a
                            for c in components
                        )
                    ),
                )

    def test_missing_and_strict(self):
        self.assertEqual(
            lab.paired(2, 2, None, 2, 1), {"repeat": None, "strict": None, "mean": True}
        )
        self.assertFalse(lab.paired(1, 2, 1, 1, 1)["repeat"])
        self.assertEqual(
            lab.paired(2, 2, 3, 0, 1), {"repeat": True, "strict": False, "mean": True}
        )
        self.assertIsNone(lab.both([{"result": True}, {"result": None}], "result"))
        self.assertEqual(
            models.bounds(["A", "B", "D"], ["B", "C", "E"], {"A": 1, "E": 0}), (0, 2)
        )
        self.assertEqual(models.bounds(["A", "B"], ["B", "A"], {}), (0, 0))

    def test_exact_intervals(self):
        left = {"a", "b", "c"}
        right = {"d", "e"}
        za = {k: 1 for k in left | right}
        fam = {k: k for k in za}
        self.assertEqual(models.permutation(left, set(), za, fam), (3, 0.25))
        fam["a"] = fam["b"] = "d"
        self.assertEqual(models.permutation(left, {"d"}, za, fam), (2, 0.5))
        self.assertEqual(models.holm([0.01, 0.03, 0.1]), [0.03, 0.06, 0.1])
        for l, r in itertools.product(range(4), repeat=2):
            a = set(range(l))
            b = set(range(10, 10 + r))
            for x in range(l + 1):
                for y in range(r + 1):
                    t = plan.limits(a, b, set(range(x)) | set(range(10, 10 + y)))
                    self.assertEqual(t["reference_can_win"], int(x > r - y))
                    self.assertEqual(t["other_can_win"], int(y > l - x))
                    self.assertEqual(
                        t["if_all_miss_high"] - t["if_all_miss_low"], l + r - x - y
                    )

    def test_family_weighting(self):
        arr = np.array([[2, 1, 3], [3, 2, 1], [0, 0, 6], [1, 5, 0]])
        hit = np.array([1, 0, 1])
        np.testing.assert_array_equal(
            models.first_ten(arr, hit, 4), [np.repeat(hit, r)[:4].sum() for r in arr]
        )

    def test_cover(self):
        self.assertEqual(plan.optimal({}), ())
        self.assertEqual(
            plan.optimal({"a": {1, 2}, "b": {2, 3}, "c": {3}, "d": {1}}), ("a", "b")
        )
        self.assertEqual(
            plan.optimal({"a": {1, 2}, "b": {2, 3}, "c": {1, 3}}), ("a", "b")
        )
        eligible = e.rows("missing_levels/comparisons.csv")
        chosen = plan.design(True)
        self.assertEqual(len(chosen), {"copd": 3, "osteo": 3, "alz": 5}[e.STUDY])

        def coverage(keys):
            return {
                (m, n, side)
                for m in e.PG
                for n in self.old
                if m != n
                for side in (m, n)
                if (set(self.old[m]) ^ set(self.old[n]))
                & set(self.old[side])
                & set(keys)
            }

        keys = [r["key"] for r in eligible if r["top_tens"]]
        self.assertEqual(coverage(chosen), coverage(keys))
        self.assertTrue(
            all(
                coverage(a) != coverage(keys)
                for a in itertools.combinations(keys, len(chosen) - 1)
            )
        )
        bounds = e.rows("shared_tests/bounds.csv")
        self.assertTrue(
            all(
                int(r["all_reference_can_win"]) == int(r["all_other_can_win"]) == 0
                for r in bounds
            )
        )
        self.assertEqual(
            sum(int(r["all_settled"]) for r in bounds),
            sum(int(r["high"]) == int(r["low"]) for r in bounds),
        )

    def test_warnings_and_signal(self):
        y = [r for (q, k), r in self.table.items() if q == e.BLOOD and r["pass"] == "1"]
        self.assertEqual(
            [r["name"] for r in y], ["pralatrexate"] if e.STUDY == "osteo" else []
        )
        for r in y:
            self.assertEqual((r["growth"], r["second_contrast"]), ("warning", "0"))
        a = {
            r["method"]: r
            for r in e.rows("shared_tests/methods.csv")
            if r["scope"] == e.MAIN
        }
        for m, ks in self.lists[e.MAIN].items():
            self.assertEqual(int(a[m]["pass"]), sum(self.primary[k] for k in ks))
            self.assertEqual(int(a[m]["clear_and_in_range"]), 0)


if __name__ == "__main__":
    unittest.main()
