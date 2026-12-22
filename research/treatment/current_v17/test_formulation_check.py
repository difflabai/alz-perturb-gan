"""Checks on donor separation, the paired tissue intervention and unit of analysis."""

import unittest
from types import SimpleNamespace

import numpy as np
import pandas as pd

from iteration_scope import local_imports, require_local

with local_imports():
    import formulation_eval as e
require_local(e, e.l)
l = e.l
i, u = l.i, l.i.u


def predictions(seed=115):
    rng = np.random.default_rng(seed)
    vectors = rng.uniform(0.01, 1, (5, 5, 16))
    return vectors / vectors.sum(2, keepdims=True)


def intact():
    old = {k: predictions(j) for j, k in enumerate(i.STATES)}
    ref = pd.DataFrame(
        np.random.default_rng(81).normal(size=(16, 3)), columns=i.STATES[1:]
    )
    other = ref.assign(generated=-ref.generated)
    return ["blank", "a", "b", "c", "d"], ref, other, old, predictions()


class TestProfiles(unittest.TestCase):
    def test_donors(self):
        # Overlap is forbidden regardless of feature values.
        q = SimpleNamespace(train=[1, 2], test=[2, 3])
        with self.assertRaises(ValueError):
            u.groups(q, None)

    def test_direction(self):
        a = np.array([[99.0, 1.0], [96.0, 5.0]])
        np.testing.assert_array_equal(u.contrast(a), [-3.0, 4.0])
        self.assertEqual(u.gap(a, np.zeros_like(a)), 5.0)

    def test_equivalence(self):
        fits = u.frozen()
        self.assertEqual(set(fits), set(u.TYPES))
        for src, part in i.TABLES:
            a, b = [i.values(src, part, f) for f in [False, True]]
            pd.testing.assert_frame_equal(
                a[list(l.REF)], b[list(l.REF)], check_exact=True
            )
        self.assertEqual(i.identity(), i.json.loads(i.RECEIPT.read_text()))

    def test_curves(self):
        rows = l.read(l.P / "held.csv")
        self.assertEqual(
            len(list(e.distances(rows))),
            len(u.TYPES if e.D != "osteo" else ["formation", "breakdown"]) * 19,
        )
        with self.assertRaises(ValueError):
            list(e.distances(rows.iloc[1:]))
        with self.assertRaises(ValueError):
            list(e.distances(pd.concat([rows, rows.iloc[:1]])))

    def test_changing_profile(self):
        a = " ".join(str(j) for j in range(1000))
        b = " ".join(str(j) for j in range(1, 1001))

        def template(x, y):
            return (
                "control\n\nSource: "
                + x
                + "\n\nMean Global prediction: "
                + y
                + "\nTarget: "
            )

        delta = i.shifted(template(a, a), template(a, b))
        self.assertEqual(
            delta,
            {
                "source_replaced": 0,
                "source_moved": 0,
                "mean_replaced": 1,
                "mean_moved": 1000,
            },
        )
        with self.assertRaises(ValueError):
            i.profiles(template(a, "x"))

    def test_immutable_compounds(self):
        self.assertEqual(i.panel(l.TRIAL).key.nunique(), i.f.PANELS[e.D][0])
        x = i.panel(l.BP)
        self.assertEqual(tuple(x.name.str.removesuffix(" anhydrous")), i.SIX)
        self.assertTrue(x.um.eq(1).all())
        self.assertEqual(x.name.str.contains("anhydrous").sum(), 1)

    def test_crossed(self):
        a = intact()
        out = l.crossed(*a)
        for method in l.DECODERS:
            # Change only the scoring direction. The response must be identical.
            np.testing.assert_allclose(out["old", method], -out["score_only", method])
            np.testing.assert_allclose(out["new", method], -out["prompt_only", method])
            self.assertGreater(
                np.max(abs(out["old", method] - out["prompt_only", method])), 0.01
            )
        self.assertEqual(len(out), len(l.DECODERS) * (len(l.ARMS) + 2))

    def test_control_changes(self):
        keys, x, y, old, f = intact()
        with self.assertRaises(AssertionError):
            l.crossed(keys, x, y.assign(direct=0.0), old, f)
        with self.assertRaises(ValueError):
            l.crossed(keys, x, y.iloc[::-1], old, f)
        with self.assertRaises(ValueError):
            l.crossed(keys, x, y, old, np.zeros_like(f))

    def test_bone(self):
        key = "new", "balanced"
        x = np.array([0.2, 0.9])
        y = np.array([0.8, -0.2])
        z = l.combine({"formation": {key: x}, "breakdown": {key: y}})
        np.testing.assert_allclose(z[key], [0.3, -0.55])
        with self.assertRaises(ValueError):
            l.combine({"breakdown": {key: y}})

    def test_pairs(self):
        scores = {(arm, "balanced"): np.arange(6.0) for arm in [*l.ARMS, *l.REF]}
        scores["score_only", "balanced"] = np.zeros(6)
        v = pd.DataFrame(l.choices(i.panel(l.BP), scores))
        w = pd.DataFrame(e.switches(v)).set_index("arm")
        self.assertEqual(w.loc["score_only", "ties"], 15)
        self.assertEqual(w.loc["new", "changed_from_old"], 0)
        with self.assertRaises(ValueError):
            list(e.switches(v.iloc[1:]))

    def test_unknown_separate(self):
        g = pd.DataFrame(
            {
                "family": ["a", "a", "b", "b"],
                "hit": [1, 0, 0, 0],
                "miss": [0, 1, 1, 0],
                "score": [1.0, 1.0, 0.5, 2.0],
            }
        )
        pairs = list(e.ordered_pairs(g))
        self.assertEqual(len(pairs), 2)
        self.assertEqual(e.concord(pairs, True)["fraction"], 0.5)
        self.assertEqual(e.concord(pairs, False)["fraction"], 1.0)
        self.assertEqual(e.concord(pairs, False, "a")["fraction"], "")

    def test_decision(self):
        def result(h, f, u):
            return SimpleNamespace(hit=h, flagged=f, unknown=u)

        self.assertTrue(e.improved(result(2, 1, 1), result(1, 1, 1)))
        for bad in (result(1, 0, 0), result(2, 2, 1), result(2, 1, 2)):
            self.assertFalse(e.improved(bad, result(1, 1, 1)))

    def test_replay_old(self):
        x = i.panel(l.TRIAL)
        t = u.INPUT
        old = l.original(l.TRIAL, t, x)
        scores = l.crossed(
            ["blank", *x.key],
            i.values(l.TRIAL, t, False),
            i.values(l.TRIAL, t, True),
            old,
            old["generated"],
        )
        l.control(l.TRIAL, x, scores)
        ranks = l.ordered(x, scores)
        prior = l.read(l.HERE / "preferences/parents.csv")
        data = e.covered(prior, ranks)
        self.assertEqual(len(data), 2 * len(ranks))
        with self.assertRaises(ValueError):
            e.covered(prior.iloc[1:], ranks)
        with self.assertRaises(ValueError):
            e.covered(prior, ranks.assign(selected=True))
        summary, comparison, drop = e.evaluate(data)
        tests = pd.DataFrame(e.verdict(summary, comparison, drop))
        self.assertEqual(
            list(tests.control.unique()), ["old", "direct", "projected", "size"]
        )
        self.assertEqual(len(tests), 8)

    @unittest.skipUnless(e.LOCK.exists(), "Await the new predictions")
    def test_real(self):
        l.run(True)
        e.run(True)
        q = l.frozen()
        self.assertEqual(len(q["ranks"]), 19 * i.f.PANELS[e.D][0])
        self.assertEqual(len(q["choices"]), 18 * 15)
        main = l.read(l.P / "summary.csv")
        self.assertTrue(main.hit.add(main.miss).add(main.unknown).eq(l.K).all())
        # No fair comparison may award a gain on unavailable family checks.
        c = l.read(l.P / "comparisons.csv")
        self.assertFalse(c.passed[c.unavailable > 0].any())


if __name__ == "__main__":
    unittest.main()
