"""Short, repeated, truncated and variable length decoder responses."""

import functools
import operator
import unittest

import numpy as np
import pandas as pd
import torch

from iteration_scope import local_imports

with local_imports():
    import full_decode as f
    from full_decode import inf
with local_imports():
    import full_rank as r
with local_imports():
    import full_eval as ev


class TestResponse(unittest.TestCase):
    def test_stop(self):
        stops = [8, 9]
        self.assertEqual(inf.split(np.array([1, 2, 9, 0]), stops, 4), (2, False))
        self.assertEqual(inf.split(np.array([2, 1, 4, 5]), stops, 4), (4, True))
        self.assertEqual(inf.split(np.array([1, 8]), stops, 2), (1, False))
        for t in ([], [1, 2], [1, 2, -1, 8], [9, 3, 1, 2], [1, 1, 2, 9, 2]):
            with self.assertRaises(ValueError):
                inf.split(np.array(t), stops, 4)

    def test_rotation(self):
        keys = ["a", "b", "c", "d", "e", "f"]
        for st in f.STATES:
            for i, s in enumerate(f.SEEDS):
                batches = inf.schedule(keys, st, s, 3)
                n = f.STATES.index(st) + 3 * i
                canonical = ["blank1", "blank2", *keys]
                self.assertEqual(
                    functools.reduce(operator.iadd, batches, []),
                    canonical[n:] + canonical[:n],
                )
                self.assertEqual([len(b) for b in batches], [3, 3, 2])

    def test_duplicate_assignment(self):
        class Net(torch.nn.Module):
            def forward(self, z):
                return (z[:, 0] * 10 + z[:, 1] + 1).reshape(-1, 1)

        raw = {"text": "+a +B -A +A . -C +absent +B", "tokens": 16, "truncated": True}
        base = pd.Series([1.0, 0.3, 0.1], index=list("ABC"))
        y, s, t = f.transform(raw, base, Net(), np.array([2, 1, 0]))
        np.testing.assert_array_equal(s, [-1, 1, -1])
        np.testing.assert_allclose(y, [2, 12, 1], atol=2.0e-6)
        self.assertEqual(
            (t["words"], t["invalid"], t["unique"], t["duplicates"], t["opposed"]),
            (7, 1, 3, 2, 1),
        )
        self.assertTrue(t["dropped"])
        for alt in [dict(raw, truncated=False), dict(raw, text=raw["text"] + " ")]:
            y, s, t = f.transform(alt, base, Net(), np.array([2, 1, 0]))
            self.assertFalse(t["dropped"])
            self.assertEqual(t["duplicates"], 3)
            np.testing.assert_allclose(y, [2, 14, 1], atol=2.0e-6)

    def test_prefix_decoded_again(self):
        class Tokenizer:
            def decode(self, t, skip_special_tokens):
                return "+A -B +C " if len(t) > 1024 else "+A -B "

        class Net(torch.nn.Module):
            def forward(self, z):
                return z[:, 2, None]

        base = pd.Series([1.0, 0.3, 0.1], index=list("ABC"))
        a = np.array([1] * 1193 + [9])
        (v, u, s), t = f.compare(a, [9], Tokenizer(), base, Net(), np.arange(3))
        self.assertTrue(t["short_truncated"])
        self.assertFalse(t["truncated"])
        np.testing.assert_allclose(v, [2, 2, 2], atol=2.0e-6)
        np.testing.assert_allclose(u, [1, 1, 0], atol=2.0e-6)
        np.testing.assert_array_equal(s, [1, -1, 1])
        self.assertEqual((t["additional"], t["changed"]), (1, 3))
        _, b = f.compare(a[-24:], [9], Tokenizer(), base, Net(), np.arange(3))
        self.assertEqual(b["changed"], 0)

    def test_blank_subtraction(self):
        v = np.array(
            [
                [[1, 1], [3, 1], [-1, 1], [0, 1], [2, 2]],
                [[1, 1], [3, 1], [-1, 1], [0, 1], [2, 2]],
                [[1, 1], [3, 1], [4, 1], [0, 1], [2, 2]],
            ],
            dtype=np.int8,
        )
        axis = np.array([2.0, 0.0])
        scores, med, avg, _proj, gap, ok = r.project(v, axis)
        np.testing.assert_allclose(scores, [[1, 1, 0], [1, 1, 0], [-1, 1, 0]])
        np.testing.assert_allclose(med, [1, 1, 0])
        np.testing.assert_allclose(avg, [1, 1, 0])
        np.testing.assert_allclose(gap, 2)
        np.testing.assert_array_equal(ok.sum(0), [2, 0, 0])
        for bad, vec in [
            (v * 0, axis),
            (v, axis * 0),
            (v[1:], axis),
            (v[:, 0:2], axis),
        ]:
            with self.assertRaises(ValueError):
                r.project(bad, vec)

    def test_controls(self):
        _, b = r.prior.frozen()
        b["source"] = "prior"
        names = ev.required(b)
        self.assertIn(r.prior.MAIN, names)
        self.assertNotIn(r.MAIN, names)
        self.assertEqual(len(set(names)), len(names))
        self.assertTrue(
            {
                "signs_generated",
                "short_generated",
                "decoded_direct",
                "decoded_projected",
            }
            <= set(names)
        )
        with self.assertRaises(ValueError):
            ev.required(b[b.method != r.prior.MAIN])
        ev.previous(f.read(r.prior.P / "summary.csv"))

    def test_one_unknown_gene_preserves_the_sample(self):
        class Tok:
            def decode(self, t, skip_special_tokens):
                return "+Unmapped"

        base = pd.Series([1.0, 0.3, 0.1], index=list("ABC"))
        (v, w, s), stat = f.compare(
            np.array([21, 8]), [8, 9], Tok(), base, None, np.arange(3)
        )
        for x in [v, w, s]:
            np.testing.assert_array_equal(x, np.zeros(3))
        self.assertTrue(np.isnan(stat["cosine"]))
        self.assertEqual(
            (
                stat["words"],
                stat["unusable"],
                stat["tokens"],
                stat["usable"],
                stat["panel"],
            ),
            (1, 1, 1, 0, 0),
        )
        z = np.zeros((3, 4, 3))
        z[:, :2, 0] = 1.0
        scores = r.project(z, np.array([1.0, 0.0, 0.0]))[0]
        np.testing.assert_allclose(scores, 1.0)
        with self.assertRaises(ValueError):
            r.project(z * 0, np.ones(3))
