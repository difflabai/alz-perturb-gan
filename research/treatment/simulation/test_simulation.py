"""Public checks require no human inputs or training cache."""

import json
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

import screen as s
import simulate
from populations import Clouds


class Geometry(unittest.TestCase):
    def test_known_change(self):
        pop = Clouds(
            np.array([[0.0, 0.0]]), np.array([[2.0, 0.0]]), np.ones(1), np.ones(1)
        )
        d, out = pop.gains(np.array([[1.0, 0.0], [-1.0, 0.0]]), [0.0, 0.2, 2.0, 4.0])
        self.assertEqual(d, 2)
        np.testing.assert_allclose(
            out, [[0, 0], [10, -10], [100, -100], [0, -200]], atol=1e-11
        )

    def test_check_directly_with_unequal_weights(self):
        rng = np.random.default_rng(77)
        x, y = rng.normal(size=(4, 7)), rng.normal(size=(11, 7))
        a, b = rng.dirichlet(np.ones(4)), rng.dirichlet(np.ones(11))
        u = s.unit(rng.normal(size=(40, 7)))
        d, out = Clouds(x, y, a, b).gains(u, [0.2, -0.2])
        self.assertAlmostEqual(d, a @ cdist(x, y) @ b)
        for i, step in enumerate([0.2, -0.2]):
            actual = [100 * (1 - (a @ cdist(x + du * step, y) @ b) / d) for du in u]
            np.testing.assert_allclose(actual, out[i], atol=1e-10)

    def test_orientation(self):
        obs = np.array([[3.0, 0.0], [1.0, 0.0], [9.0, 9.0]])
        cloud = Clouds.weighted(obs, np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]))
        self.assertEqual(cloud.gap(), 2)
        self.assertEqual(cloud.start[0, 0], 3 if s.BONE else 1)
        self.assertGreater(
            cloud.gains(np.array([[-1.0 if s.BONE else 1.0, 0.0]]), [0.2])[1][0, 0], 0
        )

    def test_zero_direction(self):
        with self.assertRaises(ValueError):
            s.unit(np.array([[0.0, 0.0]]))


class Medicines(unittest.TestCase):
    def test_ties(self):
        r = simulate.order(pd.Series([0.1, 0.7, 0.1 + 1e-12], index=["a", "c", "b"]))
        self.assertEqual(r.to_dict(), {"a": 2, "b": 3, "c": 1})
        w = s.neighbors(np.array([[0.3, 0.6, 0.3, 0.3, 0.3]]))
        np.testing.assert_allclose(w, [[1 / 6, 1 / 3, 1 / 6, 1 / 6, 1 / 6]])

    def test_ridge_constant(self):
        out = s.fit(np.eye(5), np.eye(3, 5), np.full((5, 2), 2.0))
        np.testing.assert_allclose(out, 2.0)

    def test_only_training_rna_is_requested(self):
        train, panel, _ = s.rows()
        self.assertFalse(set(train.family) & set(panel.family))

        def only_training(keys):
            self.assertEqual(list(keys), list(train.index))
            self.assertFalse(set(keys) & set(panel.index))
            return pd.DataFrame(np.ones((len(keys), 3)), index=keys)

        with patch.object(s, "vectors", side_effect=only_training) as mock:
            s.forecasts(train, panel)
        mock.assert_called_once()

    def test_published_lists(self):
        panel = s.rows()[1]
        for folder in [simulate.PHASE1, simulate.PHASE2]:
            if folder == simulate.PHASE2 and not (folder / "lock.json").exists():
                continue
            simulate.verify(folder)
            runs = s.read(folder / "runs.csv.gz")
            ranked = simulate.summarize(runs, panel, folder, True)
            for label, n in s.RUNS.items():
                picks = json.loads((folder / (label + "_picks.json")).read_text())
                for m, name in s.METHODS.items():
                    if m == "nearest" and folder == simulate.PHASE2:
                        continue
                    pool = ranked if label == "screen" else ranked[ranked.peak_screen]
                    expected = pool.sort_values(
                        [m, "key"], ascending=[False, True]
                    ).head(n)
                    self.assertEqual(picks[name], expected.key.tolist())
            self.assertEqual(len(ranked), s.N_TEST)


if __name__ == "__main__":
    unittest.main()
