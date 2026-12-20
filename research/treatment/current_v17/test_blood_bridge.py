"""Isolation, reconstruction, budget and threshold checks before OP3 scoring."""

import json
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

import blood_bridge as br
import blood_choose as ch
import blood_data as bd
import blood_evaluate as be
import blood_lab as bl
import blood_second as bs
import blood_second_eval as audit


class Unopened(unittest.TestCase):
    def test_forecasts_and_coverage(self):
        axes, c, values, orders, cutoff = ch.frozen()
        self.assertEqual(len(c), 141)
        self.assertEqual(int(c.eligible.sum()), 121)
        self.assertEqual(len(values), 2 + 4 * len(bd.TRAIN))
        self.assertEqual(len(orders), 25 * 141 * len(bd.TRAIN))
        self.assertEqual(len(axes), values["vehicle"].shape[1])
        self.assertGreater(cutoff, 0.0)
        r = bs.load("cohort.csv")
        pd.testing.assert_series_equal(r.fold, bs.partition(r).rename("fold"))
        self.assertTrue(r.groupby("family").fold.nunique().eq(1).all())
        self.assertEqual(
            [r[k].sum() for k in ("near", "exact", "proxy")], [107, 32, 100]
        )
        self.assertFalse((r.exact & ~r.near).any())
        self.assertFalse((r.proxy & ~r.near).any())
        self.assertTrue(r["proxy"].eq(r.near_lines.ge(3) & r.near).all())
        np.testing.assert_array_equal(c.inchikey, r.inchikey)
        exposure = bs.load("exposure.csv")
        self.assertTrue(
            exposure.in_range.le(
                exposure.blood_estimate.isin(["lower", "upper_only"])
            ).all()
        )
        levels = bs.load("levels.csv.gz")
        chosen = levels[levels.selected]
        self.assertFalse(chosen.sig_id.duplicated().any())
        self.assertTrue(chosen.qc_pass.eq(1).all())
        self.assertTrue(chosen.pert_dose.between(0.8, 1.25).all())
        self.assertTrue(chosen.pert_time.eq(24).all())
        self.assertTrue(
            chosen.groupby(["inchikey", "cell_iname"]).side.nunique().eq(1).all()
        )
        self.assertTrue(
            chosen.groupby(["inchikey", "cell_iname"]).pert_dose.nunique().eq(1).all()
        )
        self.assertTrue(chosen.exact.eq(chosen.pert_dose.eq(1)).all())
        fields = ["inchikey", "cell_iname"]
        first = (
            levels[levels.row >= 0]
            .sort_values(["distance", "pert_dose"])
            .groupby(fields)
            .pert_dose.first()
        )
        pd.testing.assert_series_equal(first, chosen.groupby(fields).pert_dose.first())
        for scope in ["near", "exact"]:
            included = r[r[scope]]
            s = chosen if scope == "near" else chosen[chosen.exact]
            valid = s[s.inchikey.isin(c.inchikey[c.eligible])]
            self.assertSetEqual(set(included.inchikey), set(valid.inchikey))
        all_lists = audit.frozen_sets(orders)
        for (scope, trial), g in all_lists.groupby(["scope", "train"]):
            methods = ch.MAIN if scope == "all" else br.GROUPS
            keep = set(r.inchikey[r.eligible if scope == "all" else r[scope]])
            actual = audit.check_scope(g, methods, keep)
            for k in ch.MAIN:
                raw = orders[
                    (orders.train == trial)
                    & (orders.method == k)
                    & orders.inchikey.isin(keep)
                ]
                self.assertEqual(list(raw.inchikey[:10]), actual[k])

    def test_search_excludes_each_family(self):
        rows = bs.load("features.csv.gz")
        panel = bs.load("cohort.csv").set_index("inchikey")
        for n in bd.TRAIN:
            even, odd = [
                rows[(rows.train == n) & (rows.scope == scope)].set_index("inchikey")[
                    list(br.FEATURES)
                ]
                for scope in ("even", "odd")
            ]
            seen = set()

            def record(
                a, b, train, fold, refit, check, n=n, seen=seen, even=even, odd=odd
            ):
                self.assertEqual(train, n)
                seen.add(fold)
                held = panel.index[(panel.fold == fold) & panel.near]
                families = set(panel.loc[held, "family"])
                self.assertFalse(families & set(panel.loc[a.index, "family"]))
                self.assertTrue(a.index.equals(b.index))
                expected = panel.index[panel.proxy & ~panel.family.isin(families)]
                pd.testing.assert_frame_equal(a, even.loc[expected])
                pd.testing.assert_frame_equal(b, odd.loc[expected])
                # Reconstruct the exact elite examples and validate both model logs.
                _, _, _, _, _, _, _, examples = br.one_fold(a, b, fold)
                for seed in br.SEEDS:
                    p = br.TRACES / f"study{n}-{fold}-{seed}.json"
                    info = json.loads(p.read_text())
                    self.assertEqual(info["training_examples"], bs.digest(examples))
                    self.assertEqual(info["release"], "0.19.0")
                    self.assertEqual(info["status"], "completed")
                    self.assertEqual(info["steps"][-1]["step"], 1200)
                return {}, []

            with patch.object(br, "optimize", record):
                br.fit_all(panel, {"even": even, "odd": odd}, n, False, True)
            self.assertEqual(seen, set(range(5)))

    def test_controlled_families_and_weights(self):
        ids = np.arange(30)
        t = pd.DataFrame({"family": ids // 2, "passes": ids < 10})
        same = audit.paired(ids[:10], ids[9::-1], t)
        self.assertEqual(
            (same["families"], same["low"], same["high"], same["empty"]),
            (5, 0.0, 0.0, 0),
        )
        separate = audit.paired(ids[:10], ids[10:20], t)
        self.assertEqual(
            (separate["families"], separate["low"], separate["high"]), (10, 10.0, 10.0)
        )
        with self.assertRaises(ValueError):
            audit.paired(ids[:10], ids[2:11], t)
        w = br.simplex(np.random.default_rng(2).normal(size=(64, 16)))
        self.assertTrue((w >= 0).all())
        np.testing.assert_allclose(w.sum(1), 1.0)
        np.testing.assert_allclose(br.simplex(w), w, atol=1e-12)
        checks = bs.load("weights.csv")
        self.assertEqual(len(checks), 5 * len(bd.TRAIN) * len(br.SEARCH))
        mat = checks[list(br.FEATURES)].to_numpy()
        self.assertTrue((mat >= 0).all())
        np.testing.assert_allclose(mat.sum(1), 1.0)

    def test_identity_and_boundary(self):
        p = np.eye(12)
        x, cos, win = be.recognition(p, p * 7 + 3)
        np.testing.assert_allclose(cos, 1)
        np.testing.assert_array_equal(x, 1.0)
        self.assertTrue(win.all())
        np.testing.assert_allclose(be.recognition(p, np.repeat(p[:1], 12, 0))[0], 0.5)
        # Low cell share, a negative plate score or equality to cutoff each fail.
        v = np.array([2.0, 0.0, -1.0])
        raw = np.tile(-v, (3, 1))
        q = pd.DataFrame({"share": [0.8, 0.799999, 0.8]})
        plate = raw.copy()
        plate[2] = v
        actual = bl.steps(q, raw, plate, v, 0.0)
        np.testing.assert_array_equal(actual.passes, [True, False, False])
        self.assertFalse(
            bl.steps(q, raw, plate, v, actual.opposition.iloc[0]).passes.any()
        )

    def test_decision_cannot_skip_seed_or_clinical_test(self):
        t = pd.DataFrame({"method": br.GROUPS, "hits": 1, "tail": 0.05})
        flag = t.method.isin([br.PROPOSE, "retained_22", "retained_251"])
        t.loc[flag, "hits"] = 3
        r = audit.gate("near", t, False).set_index("method")
        self.assertTrue(r.loc[br.PROPOSE, "lab_pass"])
        self.assertFalse(r.advance.any())
        t.loc[t.method == "retained_22", "hits"] = 2
        r = audit.gate("near", t, True).set_index("method")
        self.assertFalse(r.loc[br.PROPOSE, "lab_pass"])
        t.loc[flag, "hits"] = 3
        t.loc[t.method == "local", "hits"] = 2
        self.assertFalse(audit.gate("near", t, True).advance.any())


if __name__ == "__main__":
    unittest.main()
