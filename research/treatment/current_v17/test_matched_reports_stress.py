"""Check the one-person sensitivity analysis against enumeration."""

import unittest
from contextlib import redirect_stdout
from io import StringIO
from itertools import product

import pandas as pd

from iteration_scope import local_imports, require_local

with local_imports():
    import matched_reports_stress as s
require_local(s)


def envelopes(size):
    for n in range(1, size + 1):
        for a in range(n + 1):
            for b in range(a, n + 1):
                yield a, b, n


def literal(a, b, n, c, d, m):
    # One exact count per group, all possible overlap patterns.
    gaps = [p * m - q * n for p, q in product(range(a, b + 1), range(c, d + 1))]
    return -1 if max(gaps) < 0 else 1 if min(gaps) > 0 else 0


def single(a, b, n, c, d, m):
    for x, y in ((0, 0), (-1, 0), (1, 0), (0, -1), (0, 1)):
        left = [k + x for k in range(a, b + 1) if 0 <= k + x <= n]
        right = [k + y for k in range(c, d + 1) if 0 <= k + y <= m]
        if left and right:
            yield literal(min(left), max(left), n, min(right), max(right), m)


def brute(a, b, n, c, d, m):
    direction = literal(a, b, n, c, d, m)
    if not direction:
        return 0
    costs = []
    for x, y in product(range(a, b + 1), range(c, d + 1)):
        for p, q in product(range(n + 1), range(m + 1)):
            if p != x and q != y:
                continue
            if (p * m - q * n) * direction <= 0:
                costs.append(abs(p - x) + abs(q - y))
    return min(costs)


def trial(t, a, b, winner, status="complete"):
    return {
        "trial": t,
        "measure": "expanded",
        "first": "A",
        "second": "B",
        "a_lower": a,
        "a_upper": a,
        "a_n": 10,
        "b_lower": b,
        "b_upper": b,
        "b_n": 10,
        "status": status,
        "winner": winner,
    }


class Edits(unittest.TestCase):
    def test_enumeration(self):
        for x, y in product(envelopes(5), repeat=2):
            z = x + y
            with self.subTest(z=z):
                self.assertEqual(s.classify(*z), literal(*z))
                self.assertEqual(s.change(*z), brute(*z))
                self.assertCountEqual(s.options(*z), single(*z))

    def test_invalid(self):
        for z in [
            (1, 0, 3, 0, 0, 3),
            (0, 0, 0, 1, 1, 3),
            (0, 0, 3, 0, 4, 3),
            (-1, 1, 3, 0, 1, 3),
        ]:
            with self.assertRaises(ValueError):
                s.change(*z)

    def test_pair_redundancy(self):
        a = trial("one", 0, 1, "A")
        b = trial("two", 0, 1, "A")
        t, p = s.assess(pd.DataFrame([a, b]))
        self.assertEqual(t.stable.tolist(), ["", ""])
        self.assertEqual(p.stable.tolist(), ["A"])
        _, p = s.assess(pd.DataFrame([a, trial("two", 1, 0, "B")]))
        self.assertEqual(p.observed.tolist(), [""])
        self.assertEqual(p.stable.tolist(), [""])

    def test_zero_can_change_direction_missing_cannot(self):
        a = trial("one", 0, 4, "A")
        _, p = s.assess(pd.DataFrame([a, trial("two", 0, 0, "")]))
        self.assertEqual(p.stable.tolist(), [""])
        _, p = s.assess(pd.DataFrame([a, trial("two", None, None, "", "absent")]))
        self.assertEqual(p.stable.tolist(), ["A"])

    def test_bad_trial(self):
        a = trial("one", 0, 1, "A")
        with self.assertRaises(ValueError):
            s.assess(pd.DataFrame([a, a]))
        with self.assertRaises(ValueError):
            s.assess(pd.DataFrame([trial("one", 1, 0, "A")]))

    def test_replay(self):
        with redirect_stdout(StringIO()):
            s.run(True)


if __name__ == "__main__":
    unittest.main()
