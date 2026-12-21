"""Confirm counts, repeat-handling, controls and grades against the stored decoder rankings."""

import json
import unittest

import numpy as np
import pandas as pd
import torch

from iteration_scope import local_imports

with local_imports():
    import full_checks as grade
    from full_checks import P, r, read, s
    from full_sensitivity import f


class CheckDecoder(unittest.TestCase):
    def test_filter_collision_and_repeat(self):
        class Inspect(torch.nn.Module):
            def forward(self, x):
                return (x[:, 0] * 100 + x[:, 1] + x[:, 2] * 10 + x[:, 3] + 1).reshape(
                    -1, 1
                )

        raw = {
            "text": "+A +A -A -B +C +D +D -C +Unknown -D",
            "tokens": 17,
            "truncated": True,
        }
        b = pd.Series([0.1, 0.2, 0.3, 0.4], index=list("ABCD"))
        keep, clean = s.remove_repeats(raw, b, Inspect(), np.arange(4))
        np.testing.assert_allclose(keep, [34, 35, 36, 136], atol=1e-5)
        np.testing.assert_allclose(clean, [0, 12, 0, 112], atol=1e-5)
        _, empty = s.remove_repeats(
            dict(raw, text="+A -A", truncated=False), b, Inspect(), np.arange(4)
        )
        np.testing.assert_array_equal(empty, 0)

    def test_zero_and_blank_only(self):
        a = np.array([[[4.0, 0], [2.0, 0], [0, 0], [4, 0], [2, 1]]])
        axis = np.array([1.0, 0.0])
        base = s.contrasts(a, axis, "original")
        self.assertEqual(base["empty"].tolist(), [[True, False, False]])
        self.assertEqual(base["no_drug"].tolist(), [[-1.0] * 3])
        self.assertEqual(base["beats"].tolist(), [[False, True, True]])
        self.assertEqual(s.contrasts(a, axis, "empty_zero")["score"][0, 0], 0)
        self.assertEqual(s.contrasts(a, axis, "no_blank")["score"][0, 0], 0)
        self.assertTrue(s.contrasts(a, axis, "blank1")["zero"][0, 1])
        with self.assertRaises(ValueError):
            s.contrasts(a, axis, "wrong")
        with self.assertRaises(ValueError):
            s.angle(a, np.array([0.0, 0.0]))

    def test_resampling_and_budget(self):
        a = pd.DataFrame(
            {
                "parent": ["a", "b", "c", "d"],
                "trial": list("1234"),
                "drug": list("abcd"),
            }
        )
        m = pd.DataFrame(
            {
                "parent": list("abcd") * 3,
                "score": [0.0, 1.0, 2.0, 3.0, 2.0, 0.0, 4.0, 1.0, 3.0, 4.0, 2.0, 1.0],
            }
        )
        ordered = s.rank(m, a, 2)
        self.assertEqual(ordered.parent.tolist(), list("acbd"))
        self.assertEqual(ordered.picked.sum(), 2)
        with self.assertRaises(ValueError):
            s.rank(m[m.parent != "a"], a, 2)

    def test_missing_shared_results(self):
        before = pd.DataFrame(
            {
                "parent": list("abc"),
                "trial": list("ABC"),
                "drug": list("abc"),
                "picked": [True, True, False],
                "rank": [1, 2, 3],
                "state": "direct",
                "cut": "decoded",
                "pool": "all",
                "panel": "daily",
            }
        )
        altered = before.iloc[[0, 2, 1]].reset_index(drop=True)
        altered["rank"] = [1, 2, 3]
        altered["picked"] = [True, True, False]
        labels = before.assign(outcome=["unknown", "fail", "pass"], method=r.MAIN)
        q = pd.concat([before.assign(rule="original"), altered.assign(rule="first")])
        t, _ = grade.compare(q, labels)
        row = t[t.rule == "first"].iloc[0]
        self.assertEqual((row.minimum, row.maximum, row.overlap), (1, 1, 1))
        with self.assertRaises(ValueError):
            grade.compare(q, labels.iloc[1:])

    def test_locked_archives(self):
        keys, tissue, data = f.frozen()
        stats, draws, _orders, stability = s.frozen()
        self.assertEqual(len(stats), 2 * len(keys) * len(r.STATES) * len(r.SEEDS))
        self.assertEqual(
            len(draws),
            (len(keys) - 2) * len(r.STATES) * len(r.SEEDS) * len(s.METHODS) * 2,
        )
        self.assertTrue(stability.k.ge(stability.shared).all())
        for state in r.STATES:
            curve = r.project(data[state]["decoded"], tissue[state].to_numpy())
            block = draws[
                (draws.state == state)
                & (draws.cut == "decoded")
                & (draws.rule == "original")
            ]
            np.testing.assert_allclose(block.score, curve[0].ravel(), atol=1e-12)
            np.testing.assert_array_equal(block.above_gap, curve[-1].ravel())
            np.testing.assert_allclose(
                block[block["empty"]].score, block[block["empty"]].no_drug, atol=1e-12
            )
        self.assertEqual(grade.receipt(), json.loads(grade.LOCK.read_bytes()))
        baseline = read(P / "summary.csv")
        q = read(s.F / "results.csv")
        for row in q[(q.pool == "all") & (q.rule == "original")].itertuples():
            earlier = baseline[
                (baseline.method == row.cut + "_" + row.state)
                & (baseline.panel == row.panel)
            ].iloc[0]
            for k in ["n", "k", "picks", "hits", "miss", "unresolved"]:
                self.assertEqual(earlier[k], getattr(row, k))


if __name__ == "__main__":
    unittest.main()
