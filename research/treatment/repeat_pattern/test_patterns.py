"""Exercise the held plate boundary and compare optimizations with explicit enumeration."""

import unittest

import numpy as np
import pandas as pd

from assess_repeats import flip, load, loss, observed, paired, resample
from data import ALPHAS, STUDY, check, mass, read, target
from lock import FAVORITES, HIGH, choices, panels
from patterns import choose, fit, ridge, swap_index, transform
from sensitivity import all_pairs, draws, errors, joins


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.train, cls.test, _ = load()
        cls.a = dict(
            panels(
                joins(
                    cls.test[cls.test.common & ~cls.test.single],
                    read("cell_labels.csv"),
                )
            )
        )[HIGH]

    def test_splits(self):
        for s in range(2):
            x = self.train[self.train.side.ne(s)]
            t = self.test[self.test.side.eq(s)]
            check(x, t)
            for col in ("key", "family", "rna_plate", "inchikey"):
                with self.assertRaisesRegex(ValueError, "Overlap " + col):
                    check(x, t.assign(**{col: x[col].iloc[0]}))
            with self.assertRaises(ValueError):
                target(x.iloc[1:])
            v = swap_index(t)
            n = t.groupby(["rna_plate", "pert_dose"]).key.transform("size").to_numpy()
            np.testing.assert_array_equal(v != np.arange(len(t)), n > 1)

    def test_explicit_pairs(self):
        rows = all_pairs(self.a)
        for cross in [True, False]:
            o = observed(self.a, cross)
            p = rows
            if cross:
                right = self.a.set_index("rna_plate").project.to_dict()
                p = p[p.project != p.next_rna_plate.map(right)]
            if not len(p):
                self.assertEqual(len(o), 0)
                continue
            self.assertEqual(len(p), o.n.sum())
            pd.testing.assert_frame_equal(
                errors(p), loss(o, FAVORITES), check_exact=False, atol=2e-15, rtol=1e-12
            )
            np.testing.assert_allclose(
                o.next_pass * o.n, np.round(o.next_pass * o.n), atol=1e-14
            )

    def test_ridge(self):
        g = np.random.default_rng(123)
        for n, m in [(31, 9), (7, 12)]:
            x = g.normal(size=(n, m))
            y = g.normal(size=n)
            w = g.random(n)
            for alpha in [ALPHAS, [1.0]]:
                beta = ridge(x, y, w, alpha)
                for i, a in enumerate(alpha):
                    co = np.linalg.solve((x.T * w) @ x + np.eye(m) * a, (x.T * w) @ y)
                    np.testing.assert_allclose(beta[:, i], co, atol=1e-12)

    def test_fit(self):
        # Compare partialling-out with one penalized least squares fit.
        rng = np.random.default_rng(1712)
        tr = self.train[self.train.side.eq(0)]
        tr = tr[tr.key.isin(tr.key.unique()[:24])]
        te = self.a[self.a.side.eq(1)].iloc[:20]
        z = rng.normal(size=(len(te), 10))
        x = rng.normal(size=(len(tr), 10))
        y = target(tr)
        w = mass(tr)
        out = fit(tr, te, x, z, "curve")

        def matrix(t, m):
            return np.column_stack(
                [
                    np.ones(len(t)),
                    t[["log level", "direct", "separate", "adjusted"]],
                    transform(m, "unit"),
                ]
            )

        a, b = matrix(tr, x), matrix(te, z)
        for j, p in enumerate(ALPHAS):
            allx = np.vstack(
                [
                    a * np.sqrt(w[:, None]),
                    np.diag(np.r_[np.zeros(5), np.full(x.shape[1], p**0.5)]),
                ]
            )
            ally = np.r_[y * np.sqrt(w), np.zeros(a.shape[1])]
            pred = b @ np.linalg.lstsq(allx, ally, rcond=None)[0]
            np.testing.assert_allclose(out["profiles"][:, j], pred, atol=1e-10)
        # Changing all other visible profiles and scores cannot change the first prediction.
        z[1:] += rng.normal(size=z[1:].shape)
        mutated = te.copy()
        for col in ["direct", "adjusted", "separate", "log level"]:
            mutated.loc[te.index[1:], col] += 10
        np.testing.assert_allclose(
            fit(tr, mutated, x, z, "curve")["profiles"][0], out["profiles"][0]
        )
        self.assertEqual(
            choose(tr, np.zeros((len(tr), len(ALPHAS))))[0], len(ALPHAS) - 1
        )

    def test_order(self):
        expected = {"copd": (376, 6, 2), "osteo": (126, 9, 5), "alz": (153, 9, 2)}[
            STUDY
        ]
        p = paired(self.a)
        self.assertEqual((len(p), p.hit.sum(), p.repeat.sum()), expected)
        original = choices(p, FAVORITES)
        revised = choices(
            p.assign(second_direct=10, second_hit=True, repeat=True), FAVORITES
        )
        pd.testing.assert_frame_equal(original, revised)
        x, i, j = draws(self.a, 35, 240)
        self.assertEqual(i.shape, (35, len(p)))
        for col in ("key", "side", "pert_dose"):
            v = x[col].to_numpy()
            np.testing.assert_array_equal(v[i], v[j])
        v = x.rna_plate.to_numpy()
        self.assertFalse((v[i] == v[j]).any())
        order = read("orders.csv")
        self.assertTrue((order.kept <= order.capacity).all())
        np.testing.assert_allclose(order.wins + order.ties + order.losses, 1)
        np.testing.assert_allclose(order.kept + order.missed, order["repeat"])
        simple = order[order.method == "First"].set_index("plan")
        self.assertEqual(simple.at["ten", "kept"], simple.at["positive ten", "kept"])

    def test_labels_and_sampling(self):
        detail = read("within_by_label.csv")
        counts = read("by_label.csv")
        for k, x in detail.groupby("key"):
            both = (
                x[x.selection != "other"]
                .pivot(index="label", columns="selection", values="positive")
                .reindex(columns=["lower", "higher"])
                .fillna(0)
            )
            self.assertEqual(
                (both.min(axis=1) >= 2).sum(), counts.set_index("key").at[k, "direct"]
            )
        self.assertFalse(counts.clear.gt(0).any())
        w = resample(["a", "b", "a", "c"])
        np.testing.assert_allclose(w.sum(axis=1), 1)
        np.testing.assert_array_equal(w[:, 0], w[:, 2])
        self.assertEqual(flip([1, 1, 1], ["a", "b", "a"]), 0.5)


if __name__ == "__main__":
    unittest.main()
