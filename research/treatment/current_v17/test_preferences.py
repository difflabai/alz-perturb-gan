"""Checks for source separation, replay of the search and its decision rule."""

import copy
import unittest

import numpy as np

from iteration_scope import local_imports, require_local

with local_imports():
    import preference_eval as v
require_local(v)
a = v.a
h = a.h
f = a.f
s = a.s
r = a.r
e = v.e
D = a.D
P = a.P
K = a.K


class Training(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        h.setup()
        cls.features, _ = s.locked()
        cls.roster = h.inp.locked()
        cls.held = f.make_blocks(cls.features)[D]
        cls.training = s.read(P / "observations.csv")

    def test_no_leakage(self):
        held = [q for q in self.features if q["disease"] == D]
        self.assertFalse(
            {q["trial"] for q in self.training} & {q["trial"] for q in held}
        )
        self.assertFalse(
            {q["family"] for q in self.training} & {q["family"] for q in held}
        )
        self.assertEqual({a["disease"] for a in self.training}, set(h.inp.OTHER))
        with self.assertRaises(ValueError):
            h.inp.get(D, "rank_transfer/trials.csv", False)
        with self.assertRaises(ValueError):
            h.inp.summarize(self.training + [self.training[0]], self.features)
        with self.assertRaises(ValueError):
            h.inp.summarize(
                [*self.training[1:], dict(self.training[0], trial=held[0]["trial"])],
                self.features,
            )

    def test_roster(self):
        self.assertEqual(
            sum(bool(q["soft"]) for q in self.roster),
            {"copd": 19, "osteo": 39, "alz": 22}[D],
        )
        self.assertEqual(
            sum(bool(q["soft_first"]) for q in self.roster),
            {"copd": 18, "osteo": 37, "alz": 21}[D],
        )
        self.assertEqual(
            sum(q["score"] != "" for q in self.training),
            {"copd": 21, "osteo": 77, "alz": 56}[D],
        )
        self.assertEqual(
            h.inp.value("copd", {"benefit": "", "larger": "unknown"}), ("", "", "")
        )
        with self.assertRaises(ValueError):
            h.inp.value("copd", {"benefit": "", "larger": "no"})
        with self.assertRaises(ValueError):
            h.inp.value(
                "osteo",
                {"unit": "person_year", "trial": "x", "benefit": "4", "larger": "yes"},
            )
        with self.assertRaises(ValueError):
            h.inp.value("alz", {"benefit": "nan", "unit": "ADL"})
        with self.assertRaises(ValueError):
            h.inp.value(
                "alz", {"benefit": ".2", "unit": "ADL", "pooled_baseline_sd": "0"}
            )
        scale, capped, soft = h.inp.value(
            "copd", {"benefit": "-6", "unit": "points", "larger": "no"}
        )
        self.assertEqual((scale, capped, soft), (4, -1, -0.6))

    def test_fracture_ties(self):
        self.assertEqual(("magnitude" in h.OBJECTIVES), D == "osteo")
        if D != "osteo":
            drugs = [
                t for t in self.roster if t["disease"] == "osteo" and t["soft"] != ""
            ]
            self.assertEqual({float(t["magnitude"]) for t in drugs}, {1.0})
            self.assertEqual(len({t["soft"] for t in drugs}), 3)
        x = np.eye(3)
        with self.assertRaises(ValueError):
            h.effects(list("abc"), x, list("xyy"), np.ones(3))
        z, w, pairs = h.effects(list("abc"), x, list("xyy"), np.array([0.75, 0.5, 0]))
        self.assertEqual(pairs, [("a", "b"), ("a", "c")])
        np.testing.assert_allclose(w, [0.25, 0.75])
        np.testing.assert_array_equal(z, [[1, -1, 0], [1, 0, -1]])
        with self.assertRaises(ValueError):
            h.effects(list("aba"), x, list("xyz"), np.zeros(3))

    def test_unequal_families(self):
        x = np.eye(4)
        _, w, pairs = h.effects(
            list("abcd"), x, list("xxyy"), np.array([0.75, 0, 0.25, 0.5])
        )
        self.assertEqual(pairs, [("a", "c"), ("a", "d"), ("c", "b"), ("d", "b")])
        np.testing.assert_allclose(w, [1 / 3, 1 / 6, 1 / 6, 1 / 3])

    def test_originals(self):
        _z, _w, rows, start, elite = h.inputs("original")
        self.assertEqual(
            (len(rows), len(start), elite.shape),
            ({"copd": 47, "osteo": 52, "alz": 6}[D], 64, (24, 16)),
        )
        np.testing.assert_array_equal(h.inputs("soft")[3], start)
        for seed in f.SEEDS:
            ref = h.original("original", "alz", seed)
            self.assertEqual(s.sha(elite.tobytes()), ref["examples"])
            self.assertEqual(
                s.sha(f.generate(h.seed_model("alz", seed), seed).tobytes()),
                ref["records"][0]["draws"],
            )
        with self.assertRaises(ValueError):
            h.network("unexpected", 22)
        self.assertEqual(h.config("soft_measured"), ("controller",))
        with self.assertRaises(ValueError):
            h.config("wrong")

    def test_inputs(self):
        fam = {(r["disease"], r["parent"]): r["family"] for r in self.roster}
        for o in h.OBJECTIVES:
            z, w, rows, x, elite = h.inputs(o)
            if o == "synthetic":
                continue
            for d in h.inp.OTHER:
                self.assertAlmostEqual(
                    sum(v for v, r in zip(w, rows) if r[0] == d), 0.5
                )
            self.assertTrue(all(i != j and fam[d, i] != fam[d, j] for d, i, j in rows))
            if o.endswith("_measured"):
                for array in (x, z, elite):
                    self.assertFalse(np.any(array[:, f.GEN]))
        np.testing.assert_array_equal(
            h.inputs("soft_permuted")[0], h.inputs("soft_permuted")[0]
        )
        self.assertNotEqual(h.inputs("soft_permuted")[2], h.inputs("soft")[2])

    def test_model_choices(self):
        samples = {}
        for kind in h.DESIGNS:
            model = h.seed_model(kind, 22)
            shape = (
                model.recipe.num_particles,
                model.recipe.z_dim,
                model.recipe.batch_size,
            )
            self.assertEqual(
                shape, (256, 12, 128) if kind.startswith("controller") else (64, 16, 64)
            )
            samples[kind] = f.generate(model, 22)
        for base, tanh in (("alz", "alz_tanh"), ("controller_linear", "controller")):
            np.testing.assert_allclose(np.tanh(samples[base]), samples[tanh], atol=2e-7)
        with self.assertRaises(ValueError):
            list(h.selected(True, [1, 1]))
        with self.assertRaises(ValueError):
            list(h.selected(True, [-1]))
        self.assertEqual(len(h.jobs()), 46 if D == "osteo" else 32)

    def test_opportunities(self):
        z, w, _, _, elite = h.inputs("original")
        offers, proposals, _ = r.pick(z, w, elite, np.tile(elite[0], (24, 1)), "both")
        self.assertEqual(offers[""][1], "starter")
        data = {"diversity": [], "opportunities": []}
        key = r.group("original", "control", 22, 0)
        a.diversity(data, key, proposals, self.held)
        self.assertEqual(len(data["opportunities"]), 24)
        self.assertEqual(data["diversity"][0]["sets"], 1)
        self.assertAlmostEqual(float(data["diversity"][0]["cosine"]), 1.0)
        self.assertEqual(data["diversity"][0]["drugs"], K)
        self.assertIsNone(r.best_two({22: offers[""]}))
        self.assertEqual(len(a.sb.CONTROLS), 24)


class Results(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pred = a.locked()
        cls.linked = e.evidence()
        cls.obs = v.profiles(cls.linked, "updated")
        cls.panels = v.panels(cls.pred, cls.obs)

    def test_originals_match(self):
        a.historical(self.pred)
        rows = copy.deepcopy(self.pred)
        rows[0]["score"] = "-123"
        with self.assertRaises(ValueError):
            a.historical(rows)
        with self.assertRaises(ValueError):
            v.panels(rows, self.obs)
        with self.assertRaises(ValueError):
            v.panels(self.pred[1:], self.obs)

    def test_complete_pairs(self):
        runs = s.read(P / "runs.csv")
        for job in runs:
            if job["scope"] == "synthetic":
                continue
            for i, step in enumerate(h.STEPS):
                key = job["scope"], job["method"], job["seed"], str(step)
                self.assertEqual(key in self.panels, i < int(job["checkpoints"]))
                pair = key[:2] + ("both", key[-1])
                self.assertEqual(
                    pair in self.panels,
                    all(
                        (key[:2] + (str(seed), key[-1])) in self.panels
                        for seed in f.SEEDS
                    ),
                )
        self.assertEqual(
            sum(q["two_trials"] for q in self.obs.values()), 5 if D == "copd" else 0
        )
        self.assertEqual(
            sum(q["two_large"] for q in self.obs.values()), 3 if D == "copd" else 0
        )
        with self.assertRaises(ValueError):
            v.profiles([*self.linked, self.linked[0]], "updated")

    def test_graded(self):
        result = v.evaluate(True)
        self.assertEqual({x["read"] for x in result["scores"]}, set(v.READS))
        for item in result["decisions"]:
            if item["status"] == "incomplete":
                self.assertEqual(item["qualifies"], "")
                continue
            self.assertEqual(
                item["qualifies"],
                item["controls_beaten"] == 24
                and item["two_seeds_gain"]
                and item["better_untrained"]
                and item["better_earlier"] is not False,
            )
        for b in result["batches"]:
            self.assertLessEqual(b["hit_max"], b["hit_available"])
            if b["new"]:
                self.assertEqual(b["hit_best_new"], b["hit_kept"])

    def test_replay(self):
        a.freeze(dict.fromkeys(a.MODES), dict.fromkeys(a.MODES), False)
        self.assertTrue((a.sb.ROUND / "outcomes.csv").exists())


if __name__ == "__main__":
    unittest.main()
