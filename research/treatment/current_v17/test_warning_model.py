"""Synthetic and label-isolation checks for the two-stage warning comparison."""

import unittest
from unittest.mock import Mock

import numpy as np

import warning_model as m


def synthetic(seed=41):
    r = np.random.default_rng(seed)
    # Two compounds per family. Each fold has informative and missing image rows.
    family = np.repeat(np.arange(320), 2)
    group = family % 4
    y = (r.random(len(group)) < 0.25).astype(int)
    fixed = r.normal(size=(len(group), 16))
    fixed[:, 2] = y + r.normal(0, 0.05, len(y))
    cov = np.ones((len(y), 4))
    cov[::12, 0] = 0
    cov[::9, 1] = 0
    cov[::13, 2:] = 0
    fixed[~cov[:, 0].astype(bool), 2:4] = np.nan
    fixed[~cov[:, 2].astype(bool), 6:8] = np.nan
    matrices = {}
    for i in (1, 4, 5, 9, 11, 13, 15):
        z = r.normal(size=(len(group), 20))
        z /= np.linalg.norm(z, axis=1, keepdims=True)
        if i in [4, 5]:
            z[cov[:, i - 4] == 0] = 0
        matrices[i] = z @ z.T
    s = m.Study(family, group, family.copy(), fixed, matrices, cov)
    s.validate()
    return s, y


def mock_fit(a, seed, arm):
    return {"status": "completed", "steps": [{"step": 1200, "raw": a.tolist()}]}


class WarningTest(unittest.TestCase):
    def test_families_and_sizes(self):
        s, _ = synthetic()
        for k in range(4):
            for f in m.FRACTIONS:
                tr, te = s.split(k, f)
                self.assertFalse(set(s.family[tr]) & set(s.family[te]))
                self.assertEqual(len(te), 160)
                self.assertEqual(len(tr), 480 * f)
                self.assertEqual(set(s.group[tr]), set(range(4)) - {k})
        s.group[0] = 1
        with self.assertRaises(ValueError):
            s.validate()

    def test_midranks(self):
        x = np.array(
            [[1, 3, np.nan], [1, 3, np.nan], [3, 3, np.nan], [np.nan, 3, np.nan]]
        )
        z = np.array([[0, 3, 1], [4, np.nan, 3], [1, 3, 4]])
        np.testing.assert_allclose(
            m.midrank(x, z), [[-1, 0, 0], [1, 0, 0], [-1 / 3, 0, 0]]
        )
        self.assertEqual(m.midrank(x, x)[3, 0], 0)
        self.assertAlmostEqual(m.midrank(x, x)[2, 0], 2 / 3)

    def test_chemistry_ties(self):
        np.testing.assert_allclose(
            m.neighbors(np.array([[5, 4, 3, 3, 3, 2.0]])),
            [[1 / 3, 1 / 3, 1 / 9, 1 / 9, 1 / 9, 0]],
        )
        np.testing.assert_allclose(m.neighbors(np.array([[0.2, 0.1]])), [[0.5, 0.5]])

    def test_missing_kernel(self):
        k = np.array([[1, 0, 0.2, 0], [0, 0, 0, 0], [0.2, 0, 1, 0], [0, 0, 0, 0]])
        out = m.ridge(k, np.array([0, 1]), np.array([1, 0]), np.array([2, 3]))
        self.assertEqual(out[0], 1.0)
        self.assertTrue(np.isnan(out[1]))
        self.assertTrue(
            np.isnan(m.ridge(k, np.array([1]), np.array([0]), np.array([2]))[0])
        )

    def test_pair_ties_and_omissions(self):
        ab = m.pairs(
            np.array([1, 1, 1, 2, 2]),
            np.array([3, 3, 4, 5, 6]),
            np.array([1, 0, 0, 0, 1]),
        )
        np.testing.assert_array_equal(ab, ([0, 4], [2, 3]))
        v = np.array([1, 0, 0, 0, 1.0])
        z = np.stack((v, -v, v * 0), axis=1)
        np.testing.assert_array_equal(m.quality(z, ab), [1, 0, 0.5])

    def test_inputs_use_no_test_outcomes(self):
        s, y = synthetic()
        tr, te = s.split(1, 0.5)
        a = m.predict(s, tr, y[tr], te, mock_fit)
        y[te] = 1 - y[te]
        b = m.predict(s, tr, y[tr], te, mock_fit)
        np.testing.assert_array_equal(list(a[0].values()), list(b[0].values()))
        self.assertEqual(a[2], b[2])
        np.testing.assert_allclose(a[0][m.MAIN], a[0]["Original best"])
        with self.assertRaises(ValueError):
            m.predict(s, tr, y, te, mock_fit)
        with self.assertRaises(ValueError):
            s.raw(tr, y[tr], tr[:1])
        # A group's own labels must not inform its unscaled first-stage values.
        j = s.group[tr] == 2
        old = s.raw(tr[~j], y[tr][~j], tr[j])
        y[tr[j]] = 1 - y[tr[j]]
        np.testing.assert_array_equal(old, s.raw(tr[~j], y[tr][~j], tr[j]))

    def test_no_pairs_and_failure(self):
        s, y = synthetic()
        tr, te = s.split(0, 0.25)
        fit = Mock(side_effect=AssertionError("Unexpected fit"))
        a, _, log = m.predict(s, tr, np.zeros(len(tr)), te, fit)
        self.assertEqual(log["pairs"], 0)
        np.testing.assert_allclose(a[m.MAIN], 4 * a[m.MEAN], atol=1.0e-14)
        down = lambda a, seed, arm: {"status": "failed", "seed": seed, "steps": []}
        b, _, log = m.predict(s, tr, y[tr], te, down)
        self.assertTrue(np.isnan(b[m.MAIN]).all())
        self.assertTrue(np.isfinite(b[m.MEAN]).all())
        self.assertEqual([v["status"] for v in log["runs"]], ["failed", "failed"])

    def test_signal_and_shuffle(self):
        s, y = synthetic()
        values = []
        for k in range(4):
            tr, te = s.split(k, 1.0)
            a, _, log = m.predict(s, tr, y[tr], te, mock_fit)
            self.assertEqual(len(log["selected"]), 24)
            self.assertEqual(len(a), len(m.NAMES))
            ab = m.pairs(s.group[te], s.family[te], y[te])
            score = m.quality(
                np.column_stack([a[m.LAB[0]], a[m.FITTED], a[m.MAIN], a[m.NULLS[0]]]),
                ab,
            )
            ok = s.observed[te, 0] > 0
            u = te[ok]
            known = m.pairs(s.group[u], s.family[u], y[u])
            self.assertGreater(m.quality(a[m.LAB[0]][ok, None], known)[0], 0.97)
            self.assertGreater(score[0], 0.85)
            self.assertGreater(score[1], 0.85)
            self.assertGreater(score[2], 0.5)
            values.append(score)
            self.assertLess(abs(score[3] - 0.5), 0.25)
        self.assertGreater(np.mean(values, axis=0)[2], 0.62)


if __name__ == "__main__":
    unittest.main()
