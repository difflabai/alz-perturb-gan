"""Isolation, proposal retention, failure recovery and comparison gates."""

import json
import sys
import unittest
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

import iteration_control as ctl
import iteration_eval as ev
import precision_probe as probe
from iteration_eval import fit, fix, it
from iteration_scope import local_imports, require_local
from three_base import HERE, table


class Checks(unittest.TestCase):
    def test_paths(self):
        previous = sys.path.copy()
        with self.assertRaises(RuntimeError), local_imports():
            self.assertEqual(sys.path[0], str(HERE))
            sys.path.insert(0, "/other/")
            raise RuntimeError
        self.assertEqual(sys.path, previous)
        require_local(it, fit, ev, ctl, fix, probe)
        with self.assertRaises(ValueError):
            require_local(
                SimpleNamespace(__file__="/other/iteration.py", __name__="other")
            )
        self.assertEqual(fit.D, fit.cf.D)
        self.assertEqual(fit.data.LATER, fit.old.r.ids.AIDS[fit.D][1:])
        self.assertEqual(fit.P, ctl.P)
        self.assertEqual(probe.STATUS.parent.parent, HERE)

    def test_stable_ties(self):
        u = np.arange(16 * 48).reshape((48, 16))
        a, _, i = it.retain(u, np.ones(48))
        np.testing.assert_array_equal(i, np.arange(24))
        np.testing.assert_array_equal(a, u[:24])
        v = np.ones(48)
        v[31] = 2
        v[30] = 2
        a, _, i = it.retain(u, v)
        np.testing.assert_array_equal(i[:3], [30, 31, 0])
        v[0] = np.nan
        with self.assertRaises(ValueError):
            it.retain(u, v)

    def test_failed_models_keep_previous_winner(self):
        x, g, y, _, _ = ctl.fixture()
        tr = g < 3
        indices = np.flatnonzero(tr)
        counts = []

        def failed(k, a, seed):
            counts.append(k)
            return {"status": "LinAlgError"}, None

        w, _a, s = it.optimize(x[tr], g[tr], indices, y[tr], failed)
        self.assertEqual(len(set(counts)), 14)
        self.assertEqual(s.fitted.sum(), 14)
        self.assertEqual(len(s), 40)
        self.assertEqual(s.draws.eq(0).sum(), 16)
        for col in (it.ROUND1, it.PG, it.FIXED):
            np.testing.assert_array_equal(w[it.BASE], w[col])
        with self.assertRaises(ValueError):
            it.optimize(x[tr], g[tr], indices, 1 + y[tr], failed)

    def test_changes(self):
        a = list(range(5))
        b = a[::-1]
        self.assertEqual(ev.changed(a, b), {"new": 0, "changed": False, "positions": 4})
        self.assertEqual(ev.changed(a, [0, 1, 2, 3, 6])["new"], 1)
        with self.assertRaises(ValueError):
            ev.changed(a, [0, 0, 1, 2, 3])

    def test_precision_trigger(self):
        a = torch.full((64, 16, 16), 512.0)
        r = probe.compare(a)
        self.assertEqual(r["torch.float32"]["lost"], 1024)
        self.assertGreater(len(r["torch.float32"]["failed_rows"]), 0)
        self.assertEqual(r["torch.float64"]["failed_rows"], [])
        self.assertEqual(r["torch.float64"]["lost"], 0)
        a[40, 5, 8] = torch.nan
        with self.assertRaises(ValueError):
            probe.compare(a)

    def test_locking(self):
        p = ctl.P / "control/Known.json.gz"
        x, g, y, _, _ = ctl.fixture()
        tr = g < 3
        fam = np.flatnonzero(tr)
        w, a, s = it.run(x[tr], g[tr], fam, y[tr], p, False, True)
        self.assertEqual(len(a["runs"]), 14)
        self.assertEqual(len(w), 24)
        self.assertEqual(s[s.fitted].draws.sum(), 14 * 24)
        with self.assertRaises(ValueError):
            it.run(x[tr] * 0.99, g[tr], fam, y[tr], p, False, True)
        with self.assertRaises(ValueError):
            it.run(x[tr], g[tr], fam, 1 - y[tr], p, False, True)
        rec = next(iter(a["runs"].values()))
        with self.assertRaises(ValueError):
            it.run_fit(np.ones((24, 16)), rec["seed"], rec)

    def test_gate(self):
        tests = pd.DataFrame(
            [
                {
                    "rule": name,
                    "subset": "Full",
                    "fraction": 1,
                    "draws": 10000,
                    "hits": 5,
                    "unknown": 0,
                    "worst": 2,
                    "best": 3,
                    "extra": 2,
                    "extra_families": 0,
                    "gain_low": 1,
                    "gain_high": 3,
                    "order_gain_low": 0,
                    "order_gain_high": 0,
                }
                for name in dict.fromkeys(
                    [it.PG, fix.FIX, *ev.CHECKS, *ev.CHANGE.values()]
                )
            ]
        )
        for ref, repair in [(it.PG, False), (fix.FIX, True)]:
            v = tests.copy()
            v.loc[
                v.rule.eq(ref), ["extra", "worst", "best", "gain_low", "gain_high"]
            ] = 0
            _t, d = ev.decision(v, repair)
            self.assertTrue(d["clears_all"])
            self.assertEqual(d["advance"], not repair)
            for field, val in [
                ("worst", 0),
                ("gain_low", 0),
                ("extra", 1),
                ("extra_families", -1),
            ]:
                z = v.copy()
                z.loc[z.rule.eq("Forest"), field] = val
                self.assertFalse(ev.decision(z, repair)[1]["clears_all"])

    def test_records(self):
        t, _, _, _, z, c = fit.frozen()
        z2, c2 = fix.verify(t, fit.old)
        self.assertTrue(z2[z.columns].equals(z))
        self.assertEqual(len(c2), len(c) + 20 * (7 * 3 + 1))
        a = table(fix.P / "fits.csv")
        self.assertEqual(len(a), 224)
        self.assertFalse(a.duplicated(["fold", "fraction", "shuffled", "slot"]).any())
        self.assertFalse((a.before.ne("completed") & a["mode"].eq("Reused")).any())
        b = table(fit.P / "training.csv")
        self.assertEqual(len(a), int(b.fitted.sum()))
        self.assertEqual(
            len(a[a.before.ne("completed")]), int((b.fitted & b.draws.eq(0)).sum())
        )
        u = ev.changes(c2)
        self.assertEqual(len(u[u.test.eq("update")]), 4 * 3 * 5 * 4)
        self.assertEqual(len(u[u.test.eq("repair")]), 4 * (7 * 3 + 1))
        self.assertEqual(
            len(json.loads(probe.STATUS.read_text())["failures"]),
            int(a.before.ne("completed").sum()),
        )


if __name__ == "__main__":
    unittest.main()
