"""Consistency and boundary checks without source participants."""

import json
import unittest

import numpy as np
import pandas as pd

from tissue import HERE, PRIMARY, STUDY, VIEWS, account, opposite, read, review, samples


class Tests(unittest.TestCase):
    def test_direction(self):
        a = np.arange(11, dtype=float)
        np.testing.assert_allclose(
            opposite(np.stack([-a, a, np.zeros(11)]), a)[0], [1, -1, 0]
        )
        np.testing.assert_allclose(opposite(a + 100, a - 100)[0], -1)
        with self.assertRaises(ValueError):
            opposite(a, np.zeros(11))
        with self.assertRaises(ValueError):
            opposite(a * np.nan, a)

    def test_permutations(self):
        flags = np.array([0, 1, 0, 1, 1, 1])
        w, drop, b, p = samples(flags, "independent")
        np.testing.assert_allclose(w, [-0.5, 0.25, -0.5, 0.25, 0.25, 0.25])
        np.testing.assert_allclose(drop.diagonal(), 0)
        np.testing.assert_allclose(b.sum(1), 0, atol=1e-14)
        np.testing.assert_allclose(np.sort(p, axis=1), np.tile(np.sort(w), (len(p), 1)))
        np.testing.assert_allclose(b[:, flags == 1].sum(1), 1)
        np.testing.assert_allclose(b[:, flags == 0].sum(1), -1)
        x = np.random.default_rng(76).standard_normal((6, 12))
        a = pd.Series(np.arange(x.shape[1]), dtype=float)
        z = account(a, pd.DataFrame(x), w, drop, b, p)
        # Direct dense resampling verifies the compact computation.
        r, f = opposite(b @ x, a.to_numpy())
        np.testing.assert_allclose(
            np.quantile(r, [0.025, 0.975]), [z["low"], z["high"]], atol=1e-12
        )
        np.testing.assert_allclose(
            np.quantile(f, [0.025, 0.975]),
            [z["projection_low"], z["projection_high"]],
            atol=1e-12,
        )
        with self.assertRaises(ValueError):
            account(a, pd.DataFrame(x[:, :7]), w, drop, b, p)

    def test_units(self):
        flags = np.ones(11)
        w, drop, b, p = samples(flags, "paired")
        np.testing.assert_allclose(drop.diagonal(), 0)
        np.testing.assert_allclose(w, 1 / 11)
        np.testing.assert_allclose(abs(p), 1 / 11)
        np.testing.assert_allclose(b.sum(1), 1)
        for v in ([], [0, 1], [0, 0, 1, 1, 3]):
            with self.assertRaises(ValueError):
                samples(np.array(v), "independent")
        for z in samples(np.array([1, 1, 0, 0]), "culture")[2:]:
            self.assertIsNone(z)

    def test_links(self):
        m = read(HERE / "links.csv")
        t = read("individual_wells/levels.csv.gz")
        z = read(HERE / "design.csv")
        self.assertEqual(set(z.key), set(m.key))
        self.assertTrue(m.key.is_unique)
        for row in m.itertuples():
            self.assertEqual(row.levels, len(t[t.key.eq(row.parent)]))
        if not m.levels.sum():
            self.assertEqual(STUDY, "osteo")
            return
        v = read(HERE / "transfer.csv")
        self.assertEqual(len(v), m.levels.sum())
        self.assertTrue(v.correlation.abs().le(1).all())
        self.assertTrue(v.drop_min.isna().equals(v.plates.lt(2)))
        for _, u in v.groupby("key"):
            self.assertEqual(u[u.main].level.tolist(), [u[u.plates.ge(2)].level.max()])

    def test_frozen(self):
        review(True)
        s = read(HERE / "results.csv")
        self.assertFalse(s.duplicated(["key", "scale", "direction"]).any())
        self.assertTrue(s.genes.ge(0.8 * s.finite).all())
        key = PRIMARY[STUDY]
        self.assertEqual(set(s[s.primary].key), {key})
        self.assertEqual(set(s[s.primary].direction) & set(VIEWS), set(VIEWS))
        self.assertFalse(
            json.loads((HERE / "decision.json").read_text())["changes_lab_decisions"]
        )
        if STUDY == "alz":
            self.assertNotIn("p", s)
            self.assertEqual(len(s[s.set_1.notna()]), 20)
            self.assertTrue(s.set_1.isna().equals(s.set_2.isna()))
        else:
            self.assertTrue(s.p.between(1 / 10001, 1).all())
            self.assertTrue(s.low.lt(s.high).all())
        if STUDY == "osteo":
            z = read(HERE / "design.csv")
            self.assertEqual(int(z[z.primary].iloc[0].breakdown_pairs), 225)
            self.assertLess(z[z.primary].iloc[0].breakdown_leave_max, 0)


if __name__ == "__main__":
    unittest.main()
