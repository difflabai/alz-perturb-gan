"""Check gene orientation, amount assignment, sparse signed outputs and replay."""

import unittest

import numpy as np
import torch

import gene_first as first
import gene_generate as gen
import gene_inputs as g
import gene_match as m


class TestMatch(unittest.TestCase):
    def test_axis(self):
        a = g.read(g.OUT / "genes.csv.gz")
        self.assertEqual(len(a), 16044)
        self.assertTrue(
            a.ensembl_id.is_unique
            and a.gene.is_unique
            and a.gene.is_monotonic_increasing
        )
        q = m.choices()
        i, j, k = m.pairs(q)
        self.assertEqual(len(q), 114)
        self.assertEqual(len(i), 1672)
        self.assertTrue(np.array_equal(q.plate.to_numpy()[i], q.plate.to_numpy()[j]))
        self.assertTrue(np.array_equal(q.um.to_numpy()[i], q.um.to_numpy()[j]))
        self.assertFalse(np.any(q.family.to_numpy()[i] == q.family.to_numpy()[j]))
        self.assertEqual(set(k), set(range(4)))

    def test_blanks(self):
        p = np.array([[1, 0], [2, 1], [3, 0]], float)
        q = np.array([[2, 1], [3, 4], [0, 1]], float)
        i, j = np.triu_indices(3, 1)
        z = m.credits(i, j, p, q)
        np.testing.assert_array_equal(
            z, m.credits(i, j, p + np.array([1000, 30]), q - 4)
        )
        np.testing.assert_array_equal(z, 1 - m.credits(i, j, -p, q))
        np.testing.assert_array_equal(m.credits(i, j, p, p), 1)
        np.testing.assert_array_equal(m.credits(i, j, p, np.zeros_like(q)), 0.5)
        np.testing.assert_array_equal(
            m.credits(i, j, np.eye(2)[[0, 1, 0]], np.ones((3, 2))), 0.5
        )

    def test_signed_lists(self):
        vec, log = gen.words(
            "+ABC +ABC -abc -DEF +NONAME +DEF", True, {"ABC": 0, "DEF": 1}
        )
        np.testing.assert_array_equal(vec, [0, -1])
        self.assertEqual(log["both"], 1)
        self.assertEqual(log["valid"], 4)
        self.assertEqual(log["unique"], 2)

    def test_expected(self):
        first_logits = torch.tensor([0.0, 1.0, -2.0, 0.5, -1.0, 1.5, 3.0])
        last_logits = torch.arange(28, dtype=torch.float32).reshape(4, 7)
        v, z = first.paths(first_logits, last_logits, [5, 6], [0, 1, 2, 3], [4])
        a = torch.softmax(first_logits, 0).numpy()
        b = torch.softmax(last_logits, 1).numpy()
        np.testing.assert_allclose(v, (a[0] - a[1] + a[2] - a[3]) * b[0, 5:], atol=2e-7)
        self.assertAlmostEqual(z["covered"], a[:4].sum() * b[0, 5:].sum(), places=6)

    def test_labels(self):
        t = m.choices()
        n = len(t) // 2
        u = m.swap_test(t, np.arange(2 * n), np.random.default_rng(212))
        np.testing.assert_array_equal(t.plate, t.plate.iloc[u])
        np.testing.assert_array_equal(t.um, t.um.iloc[u])
        np.testing.assert_array_equal(u[n:] - u[:n], n)
        self.assertEqual(len(np.unique(u)), len(t))

    def test_archives(self):
        mat = first.frozen()
        self.assertEqual(set(mat), set(g.STATES))
        meta, v = gen.frozen()
        self.assertEqual(tuple(v.shape), (3456, 16044))
        self.assertEqual(len(meta), len(v))
        self.assertTrue(np.isin(v, [-1, 0, 1]).all())
        self.assertEqual(meta.groupby(["seed", "limit", "state"]).ngroups, 30)
        self.assertEqual(len(g.read(g.OUT / "inputs.csv")), 1384)


if __name__ == "__main__":
    unittest.main()
