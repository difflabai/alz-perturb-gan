"""Adversarial controls for the two-disease preference search."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from iteration_scope import local_imports, require_local

with local_imports():
    import rank_transfer_eval as e
    import rank_transfer_fit as f
    import rank_transfer_patch as correction
    import rank_transfer_precision as precise
    import rank_transfer_rank as r
require_local(f, precise, correction, r, e)
s = f.src


class Splits(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        f.setup()
        cls.t, cls.y = s.locked()
        cls.z, cls.w, cls.pairs, cls.start, cls.elite = f.inputs("both")

    def test_no_test_labels(self):
        roster = [a for a in self.t if a["disease"] == s.HELD]
        self.assertFalse({i["trial"] for i in self.y} & {i["trial"] for i in roster})
        self.assertEqual(len(self.t), 68)
        self.assertEqual(len(roster), s.COUNT[s.HELD])
        self.assertEqual(len(self.y), {"alz": 11, "copd": 28, "osteo": 34}[s.HELD])
        with self.assertRaises(ValueError):
            s.payload(s.HELD, "everyday/results.csv", False)
        y = [
            *self.y,
            {
                "disease": s.HELD,
                "parent": roster[0]["parent"],
                "trial": roster[0]["trial"],
                "outcome": "pass",
            },
        ]
        with self.assertRaises(ValueError):
            s.validate(self.t, y)
        with self.assertRaises(ValueError):
            s.validate([dict(self.t[0], outcome="fail"), *self.t[1:]], self.y)

    def test_pinned_matrix(self):
        self.assertEqual(s.HELD, e.D)
        self.assertEqual(
            s.OUTPUT.resolve(), Path(__file__).resolve().parent / "rank_transfer"
        )
        manifest = json.loads(s.PROOF.read_bytes())
        self.assertEqual(s.manifest(), manifest["inputs"])
        for file in s.FILES:
            self.assertEqual(s.digest(s.HERE / file), manifest["sources"][s.HELD][file])

    def test_transitive_group(self):
        data = [
            {"parent": name, "block": part, "targets": targets}
            for name, part, targets in [
                ("P1", "X", "ta"),
                ("P2", "X", "tb"),
                ("P3", "Z", "tb|tc"),
                ("P4", "Y", "tc"),
                ("P5", "J", ""),
                ("P6", "I", ""),
            ]
        ]
        self.assertEqual(
            [a["family"] for a in s.group(data)], ["P1"] * 4 + ["P5", "P6"]
        )
        with self.assertRaises(ValueError):
            s.group(data + [data[0]])

    def test_chemical_families(self):
        fam = {v["parent"]: v["family"] for v in self.t}
        held = {v["family"] for v in self.t if v["disease"] == s.HELD}
        self.assertFalse({fam[y["parent"]] for y in self.y} & held)
        labels = {v["parent"]: v["outcome"] for v in self.y}
        self.assertEqual(len(self.pairs), {"copd": 47, "osteo": 52, "alz": 6}[s.HELD])
        self.assertEqual(len(held), {"copd": 12, "osteo": 3, "alz": 32}[s.HELD])
        totals = {}
        for (d, a, b), wt in zip(self.pairs, self.w, strict=True):
            self.assertNotEqual(d, s.HELD)
            self.assertNotEqual(fam[a], fam[b])
            self.assertEqual([labels[a], labels[b]], ["pass", "fail"])
            totals[d] = totals.get(d, 0) + wt
        self.assertEqual(len(totals), 2)
        np.testing.assert_allclose(list(totals.values()), [0.5, 0.5])

    def test_group_vote(self):
        x = np.arange(5)[:, None]
        z, w, p = f.pair_data(
            x, ["pass", "pass", "fail", "fail", "fail"], ["a", "a", "b", "a", "c"]
        )
        self.assertEqual(p, [(0, 2), (0, 4), (1, 2), (1, 4)])
        np.testing.assert_allclose(w, [0.25] * 4)
        np.testing.assert_equal(z[:, 0], [-2, -4, -1, -3])
        with self.assertRaises(ValueError):
            f.pair_data(x[:2], ["pass", "fail"], ["a", "a"])

    def test_group_imbalance(self):
        x = np.arange(4)[:, None]
        _, w, _ = f.pair_data(x, ["pass", "fail", "fail", "fail"], list("abbc"))
        np.testing.assert_allclose(w, [0.25, 0.25, 0.50])

    def test_midrank(self):
        x = np.array([[0, 2], [1, 2], [1, 2], [3, 2]])
        np.testing.assert_equal(
            f.midrank(x), np.array([[-0.75, 0], [0, 0], [0, 0], [0.75, 0]])
        )
        with self.assertRaises(ValueError):
            f.midrank(np.array([[1.0], [np.nan]]))

    def test_training_banks(self):
        self.assertEqual(self.start.shape, (64, 16))
        self.assertEqual(self.elite.shape, (24, 16))
        _, _, order = f.quality(self.z, self.w, self.start)
        np.testing.assert_equal(self.start[order[:24]], self.elite)
        a = f.inputs("shuffled")
        np.testing.assert_equal(a[3], self.start)
        self.assertNotEqual(a[2], self.pairs)
        self.assertEqual(
            [s.FEATURES[j] for j in f.GEN],
            [
                "generated",
                "gene_generated",
                "balanced_generated",
                "short_generated",
                "decoded_generated",
                "delta_generated",
            ],
        )
        self.assertEqual(f.active("targets"), [0, 1, 2])

    def test_mask_proposals_and_starters(self):
        for scope in ["without_generated", "targets"]:
            z, w, _, start, elite = f.inputs(scope)
            drop = sorted(set(f.STD) - set(f.active(scope)))
            for x in [z, start, elite]:
                self.assertFalse(x[:, drop].any())
            a = np.ones((24, 16))
            a[4, f.active(scope)] = 0
            a[5:8, :] = 2
            offers, rows, stats = r.pick(z, w, elite, a, scope)
            for v, k in offers.values():
                self.assertFalse(v[drop].any())
            self.assertEqual(len(rows), 23)
            self.assertEqual(stats["clipped"], 3 * len(f.active(scope)))

    def test_pair_order_and_start_precedence(self):
        z = np.zeros((1, 16))
        z[0, 0] = 1
        bank = np.eye(16)
        a, b, o = f.quality(z, np.ones(1), bank)
        self.assertEqual(list(a[:2]), [1, 0.5])
        self.assertEqual(b[0], 1)
        self.assertEqual(o[0], 0)
        offers, _, _ = r.pick(z, np.ones(1), bank, bank, "both")
        self.assertEqual(offers[""][1], "starter")
        self.assertEqual(offers["_only"][1], "1")
        offers, _, _ = r.pick(z, np.ones(1), bank[1:], bank, "both")
        self.assertEqual(offers[""][1], "1")

    def test_two_seeds_only(self):
        a = np.eye(16)
        self.assertIsNone(r.best_two({22: (a[0], "1")}))
        v, t = r.best_two({251: (a[1], "2"), 22: (a[0], "1")})
        np.testing.assert_allclose(v, (a[0] + a[1]) / 2)
        self.assertEqual(t, "1|2")

    def test_probe_known_direction(self):
        z, w, _, _, elite = f.inputs("synthetic")
        _, _, truth, test, weight = r.synth_inputs()
        self.assertAlmostEqual(f.quality(test, weight, truth[None, :])[0][0], 1)
        self.assertAlmostEqual(f.quality(test, weight, -truth[None, :])[0][0], 0)
        base = r.simple("synthetic", z, w, elite)
        self.assertGreater(f.quality(test, weight, base["ridge"][None, :])[0][0], 0.8)

    def test_prior_roundtrip(self):
        seed = 22
        with tempfile.TemporaryDirectory() as td:
            dest = Path(td) / "replica.npz"
            tr = f.network(seed)
            sig = f.capture(tr, dest)
            with np.load(dest, allow_pickle=False) as data:
                self.assertTrue(any(k.startswith("prior.") for k in data.files))
                self.assertTrue(any(k.startswith("G.") for k in data.files))
            np.testing.assert_equal(f.generate(tr, seed), f.restore(dest, seed, sig))
            dest.write_bytes(dest.read_bytes()[:-1])
            with self.assertRaises(ValueError):
                f.restore(dest, seed, sig)

    def test_before_after_crash(self):
        sample = {
            "scope": "both",
            "seed": 22,
            "source": "x",
            "examples": "y",
            "pairs": 8,
            "status": "_LinAlgError",
            "records": [{"step": 0, "params": "a", "draws": "b"}],
        }
        new = dict(sample, status="ok")
        precise.compare(sample, new)
        for damaged in [
            dict(new, seed=14),
            dict(new, records=[]),
            dict(new, records=[{"step": 0, "params": "x", "draws": "b"}]),
        ]:
            with self.assertRaises(ValueError):
                precise.compare(sample, damaged)
        with self.assertRaises(ValueError):
            precise.compare(new, sample)

    def test_checkpoint_receipt(self):
        sample = {
            "scope": "both",
            "seed": 22,
            "source": f.fingerprint(),
            "examples": s.sha(self.elite.tobytes()),
            "pairs": len(self.pairs),
            "status": "_LinAlgError",
            "failed_at": 300,
            "records": [{"step": 0}],
        }
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "record.json"

            def examine(data):
                s.store_json(path, data, False)
                return r.log_for(path, "release", "both", 22, self.elite, self.pairs)

            self.assertEqual(sample, examine(sample))
            for damaged in [
                dict(sample, failed_at=301),
                dict(sample, failed_at=5000),
                dict(sample, status="ok"),
                dict(sample, seed=251),
                dict(sample, diagnostic=correction.proof()),
            ]:
                with self.assertRaises(ValueError):
                    examine(damaged)

    def test_spread(self):
        test = r.initial_spread(self.elite, 22)
        self.assertLess(test["distinct_centers"], 48)
        if s.HELD == "alz":
            self.assertGreater(
                float(test["variance_direct"]) / float(test["variance_release"]), 600000
            )
        with self.assertRaises(ValueError):
            correction.patch(b"bad")


class Evaluation(unittest.TestCase):
    def test_tied_cut(self):
        a = r.cut([0.3, 0.3, 0.5, 0.1], 2)
        self.assertEqual([k for k, v in a], [2, 0, 1, 3])
        self.assertEqual([v["picked"] for k, v in a], [True, True, False, False])
        self.assertEqual([float(v["share"]) for k, v in a], [1, 0.5, 0.5, 0])
        with self.assertRaises(ValueError):
            r.cut([float("inf")], 1)

    def test_uniform_tail(self):
        self.assertAlmostEqual(e.chance(25, 1, 4, 1), 0.16)
        self.assertAlmostEqual(e.chance(4, 2, 2, 2), 1 / 6)
        self.assertAlmostEqual(e.chance(39, 2, 4, 0), 1)
        self.assertAlmostEqual(e.chance(39, 2, 4, 2), 6 / 741)

    def test_shared_unknown_cancels(self):
        obs = {
            k: {"family": k, "hit": int(k == "x"), "unknown": int(k in "yz")}
            for k in "wxyz"
        }
        a = {"w": 0, "x": 1, "y": 1, "z": 0}
        b = {"w": 1, "x": 0, "y": 1, "z": 0}
        d = e.delta(a, b, obs)
        self.assertEqual(
            [d[k] for k in ["gain", "low", "high", "shared", "drop_low", "drop_high"]],
            [1, 1, 1, 1, 0, 1],
        )
        d = e.delta(a, {"w": 0, "x": 0, "y": 1, "z": 1}, obs)
        self.assertEqual(d["low"], 0)
        d = e.delta(a, {"w": 0.5, "x": 0, "y": 1, "z": 0.5}, obs)
        self.assertEqual(d["low"], 0.5)
        with self.assertRaises(ValueError):
            e.delta(a, {"w": 1}, obs)

    def test_evidence(self):
        original = e.evidence()
        v = e.endpoints(original, "original")
        add = e.endpoints(original, "updated")
        self.assertEqual(set(v), set(add))
        self.assertEqual(
            sum(i["outcome"] != add[k]["outcome"] for k, i in v.items()),
            2 if s.HELD != "osteo" else 0,
        )
        self.assertTrue(all(i["trial"] == add[k]["trial"] for k, i in v.items()))
        self.assertEqual(sum(a["both"] for a in add.values()), 0)
        self.assertEqual(sum(r["hit"] for r in v.values()), e.EXPECT[2])
        self.assertTrue(
            all(
                a["positive"] + a["negative"] + a["unresolved"] == a["studies"]
                and 0 <= a["low"] <= a["high"] <= 1
                for a in add.values()
            )
        )

    def test_wrong_arm_or_endpoint(self):
        extra = s.read(e.EXTRA)[0]
        row = e.select(s.read(e.HERE / "everyday/results.csv"))[extra["trial"]]
        self.assertEqual(e.reviewed(row, extra), extra["revised"])
        for k in (
            "active_n",
            "control_value",
            "drug",
            "active_id",
            "control_id",
            "revised",
        ):
            with self.assertRaises(ValueError):
                e.reviewed(row, dict(extra, **{k: "9999999"}))
        with self.assertRaises(ValueError):
            e.reviewed(dict(row, outcome="pass"), extra)
        with self.assertRaises(ValueError):
            e.reviewed(row, dict(extra, operator="<", p=".97"))

    def test_unavailable_exit(self):
        exams = e.evidence()
        for row in exams:
            if row["ae_per_100"] == "":
                self.assertEqual(row["exit_alert"], "unknown")
            self.assertEqual(
                row["any_flag"], bool(row["earlier_flag"]) or row["exit_alert"] == "yes"
            )
        example = next(row for row in exams if row["ae_per_100"])
        a = e.select(s.read(e.HERE / "completion/review_queue.csv"))[example["trial"]]
        b = e.select(s.read(e.HERE / "recovery/trials.csv"))[example["trial"]]
        with self.assertRaises(ValueError):
            e.harm(b, dict(a, ae_per_100="120"))

    def test_label_source(self):
        self.assertEqual(len(e.CONTROLS), 24)
        self.assertEqual(len(e.STRICT), 22)
        self.assertEqual(len({e.sb.label(x) for x in e.CONTROLS}), 24)
        self.assertEqual(len(s.FEATURES), 16)
        self.assertEqual(len(f.jobs()), 14)
        self.assertEqual(e.sb.ROUND.parent, s.HERE.parents[1] / "rounds")

    def test_publication_counts_stay_separate(self):
        import rank_transfer_followup as h

        a = h.review(True)
        self.assertEqual(s.HELD, h.D)
        self.assertEqual(len(a), 3 if s.HELD == "copd" else 4)
        for r in a:
            self.assertAlmostEqual(
                r["extra_per_100"],
                100 * (r["active"] / r["n_active"] - r["placebo"] / r["n_placebo"]),
            )
            self.assertLess(r["lower"], r["extra_per_100"])
            self.assertLess(r["extra_per_100"], r["upper"])
        if s.HELD == "copd":
            self.assertEqual([t["n_active"] for t in a], [23, 28, 28])
            self.assertEqual([t["active"] for t in a], [5, 5, 3])
        else:
            self.assertEqual(a[0]["active"], 25)
            self.assertEqual(a[0]["placebo"], 12)
            self.assertTrue(a[0]["lower"] > 0)
        with (
            patch.object(
                h,
                "records",
                return_value=[(*h.records()[0][:3], 1000, *h.records()[0][4:])],
            ),
            self.assertRaises(ValueError),
        ):
            h.review(True)


class PublishedResults(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = e.evaluate(True)
        cls.scores = {
            (t["read"], *(str(t[i]) for i in r.KEYS)): t for t in cls.data["scores"]
        }

    def test_two_seeds_or_absent(self):
        runs = s.read(e.P / "runs.csv")
        for ver in r.OPTIONS:
            for scope in f.SCOPES:
                group = [a for a in runs if a["version"] == ver and a["scope"] == scope]
                if not group:
                    self.assertIn(ver, precise.VERSIONS)
                    continue
                self.assertEqual({int(q["seed"]) for q in group}, set(f.SEEDS))
                if scope == "synthetic":
                    continue
                for i, step in enumerate(f.STEPS):
                    want = {q["seed"] for q in group if int(q["checkpoints"]) > i}
                    if len(want) == 2:
                        want.add("both")
                    for variant in (ver, ver + "_only"):
                        actual = {
                            run
                            for read, key, m, run, n in self.scores
                            if (read, key, m, n)
                            == ("updated", scope, variant, str(step))
                        }
                        self.assertEqual(actual, want)

    def test_control_coverage(self):
        for read in e.READS:
            for m in e.CONTROLS:
                d = self.scores[read, *e.sb.key(m)]
                self.assertEqual(d["hit"] + d["miss"] + d["unknown"], e.K)
                self.assertEqual(
                    d["yes2"] + d["miss2"] + d["unknown2"] + d["absent2"], e.K
                )
            for outcome in self.data["decision"]:
                if outcome["read"] != read:
                    continue
                name = outcome["version"]
                ids = [
                    d
                    for d in self.data["differences"]
                    if (d["read"], d["version"]) == (read, name)
                ]
                present = (read, *e.sb.key(name)) in self.scores
                self.assertEqual(outcome["status"] == "finished", present)
                self.assertEqual(len(ids), 48 if present else 0)
                if present:
                    wins = {
                        r["reference"]
                        for r in ids
                        if not r["fractional"] and r["better"]
                    }
                    self.assertEqual(outcome["strict_controls_beaten"], len(wins))
                    self.assertEqual(
                        outcome["controls_beaten"], len(wins & set(e.STRICT))
                    )
                    self.assertEqual(
                        outcome["qualifies"],
                        set(e.STRICT) <= wins and outcome["two_seeds_gain"],
                    )

    def test_matching_trial_and_order(self):
        submitted = json.loads((e.sb.ROUND / "picks.json").read_bytes())
        received = e.select(s.read(e.sb.ROUND / "outcomes.csv"), "id")
        self.assertEqual(len(received), s.COUNT[s.HELD])
        for m in [*e.CONTROLS, *r.OPTIONS]:
            k = ("original", *e.sb.key(m))
            label = e.sb.label(m)
            self.assertEqual(k in self.scores, label in submitted)
            if k not in self.scores:
                continue
            top = submitted[label]
            self.assertEqual(len(set(top)), e.K)
            self.assertEqual(
                self.scores[k]["hit"],
                sum(received[v]["outcome"] == "pass" for v in top),
            )
        for (read, *k), values in self.scores.items():
            self.assertEqual(values["picks"], self.scores["original", *k]["picks"])
            self.assertEqual(values["both"], 0)
            self.assertTrue(0 <= values["chance"] <= 1)
            self.assertLessEqual(
                values["all_studies_low"], values["all_studies_high"] + 1e-12
            )

    def test_artificial_control(self):
        synth = s.read(s.OUTPUT / "synthetic.csv")
        truth = [a for a in synth if a["method"] == "truth"]
        self.assertEqual(len(truth), 1)
        self.assertAlmostEqual(float(truth[0]["test"]), 1)
        self.assertEqual(int(truth[0]["signs"]), int(truth[0]["n"]))
        self.assertTrue(all(0 <= float(a["test"]) <= 1 + 1e-12 for a in synth))

    def test_cannot_change_checkpoint(self):
        logs = r.locked()
        mode = "release"
        example = next(iter(logs["checkpoints"][mode]))
        file = r.MODEL / mode / example

        def altered(path):
            return "wrong" if path == file else real(path)

        real = s.digest
        with (
            patch.object(s, "digest", side_effect=altered),
            self.assertRaises(ValueError),
        ):
            r.locked()


if __name__ == "__main__":
    unittest.main()
