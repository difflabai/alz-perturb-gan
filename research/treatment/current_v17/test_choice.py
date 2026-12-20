"""Small counterexamples for rank ties, duplicate lists and ceiling calculations."""

import unittest
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd

from iteration_scope import local_imports

with local_imports():
    import choice_chart as chart
    import choice_eval as grade
    import choice_replay as search


class Choices(unittest.TestCase):
    def test_stable_order(self):
        x = np.array([0, 1, 0, 1, 1, 1, 0, 0])
        np.testing.assert_array_equal(search.order(x), [1, 3, 4, 5, 0, 2])
        with self.assertRaises(ValueError):
            search.order(np.full(7, np.nan))

    def test_zero_weights_can_tie(self):
        x = np.array([[0, 1], [1, 1], [0, 0], [0, 1]])
        a = search.dominance(x)
        self.assertEqual(a.strict.to_list(), [0, 0, 1, 0])
        self.assertEqual(a.beats.to_list(), [0, 0, 2, 2])
        self.assertEqual(a.identical.to_list(), [1, 0, 0, 1])
        # A later candidate tying on the only selected feature stays behind.
        self.assertEqual(np.argmax(x @ [0.0, 1.0]), 0)

    def test_bound_on_vertices_and_interiors(self):
        rng = np.random.default_rng(22)
        for n in (6, 32, 101):
            x = rng.integers(0, 5, (n, 4))
            a = search.dominance(x)
            for w in np.vstack([np.eye(4), rng.dirichlet(np.ones(4), 100)]):
                idx = search.order(x @ w)[:5]
                self.assertTrue((a.beats.iloc[idx] < 5).all())

    def test_sets_and_unknowns(self):
        a = pd.DataFrame(
            [[0, 1, 2, 3, 4], [1, 0, 4, 3, 2]], columns=grade.PICKS
        ).assign(fold=0)
        t = pd.DataFrame({"fold": [0] * 6 + [1]})
        y = np.array(["pass", "unknown", "fail", "pass", "fail", "pass", "unknown"])
        b = grade.assess(a, t, y)
        self.assertEqual(len(grade.members(b)), 1)
        self.assertEqual(
            grade.count(grade.trials(b), y), {"n": 5, "passed": 2, "unknown": 1}
        )
        self.assertEqual(b.credited.to_list(), [2, 2])
        self.assertEqual(b.unclear.to_list(), [1, 1])
        for v in (-1, 1, 6, 7):
            z = a.copy()
            z.loc[0, "pick1"] = v
            with self.assertRaises(ValueError):
                grade.assess(z, t, y)

    def test_published_counts(self):
        start, new, selected = chart.totals()
        self.assertEqual(start[1:], new[1:])
        self.assertEqual(selected[0], 20)
        root = ET.fromstring(chart.render())
        self.assertIn(f"{start[1]} of {start[0]} passed", list(root.itertext()))
        self.assertEqual(chart.DEST.read_text(), chart.render())

    def test_coverage_and_replay(self):
        import json

        self.assertEqual(
            json.loads((search.P / "lock.json").read_text()), search.receipt()
        )
        r = search.table(search.P / "diagnosis.csv")
        q = r[r.method.eq(search.PG)]
        self.assertEqual(q.rules.sum(), 768)
        self.assertTrue((q.top_train_best <= q.held_max_combined).all())
        self.assertTrue((q.held_max_combined >= q.held_max_single).all())
        self.assertTrue((q.top_train_best >= q.top_train_pair_winner).all())
        self.assertTrue((q.new_lists <= q.distinct_lists).all())
        for name, t in r.groupby("method"):
            draws = 64 if name == search.BASE else 192
            self.assertEqual(t.rules.to_list(), [draws] * 4)


if __name__ == "__main__":
    unittest.main()
