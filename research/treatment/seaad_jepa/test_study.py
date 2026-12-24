"""Public data-free tests. Run here under each pinned ParticleGAN release."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

import encoder
import hybrid
import metrics as mt
import model as m
import predict
import prepare
import score


def fixture():
    g = np.random.default_rng(8)
    donor = np.repeat(np.arange(8), 9)
    x = g.poisson(0.35, (len(donor), 64)).astype(np.float32)
    x[:, 0] += 1
    y = prepare.log_counts(x)
    return {
        "counts": x,
        "donor": donor,
        "stage": np.tile(np.arange(4), 2),
        "subtype": np.arange(len(x)) % 6,
        "mean": y.mean(0),
        "sd": y.std(0) + 1e-6,
        "W": np.eye(64, 50, dtype=np.float32),
        "pc_sd": np.ones(50, dtype=np.float32),
    }


class SplitTests(unittest.TestCase):
    def test_registered(self):
        train, hold, _ = prepare.split_plan("original")
        self.assertEqual((len(train), len(hold)), (33, 4))
        donors = []
        for f in ("0", "1", "2"):
            a, b, _ = prepare.split_plan(f)
            self.assertFalse(set(a) & set(b))
            donors += b
        self.assertCountEqual(donors, train + hold)

    def test_identity(self):
        with tempfile.TemporaryDirectory() as root:
            p = Path(root) / "f.npz"
            digest = prepare.save(p, {"test": np.arange(5)})
            self.assertEqual(prepare.checked(p, digest), p)
            p.write_bytes(b"corrupt")
            with self.assertRaises(ValueError):
                prepare.checked(p, digest)

    def test_training_only(self):
        with tempfile.TemporaryDirectory() as root:
            p = Path(root) / "original"
            p.mkdir()
            import json

            d = fixture()
            train, _, s = prepare.split_plan("original")
            d.update(
                ids=np.array(train),
                stage=np.array([s[i] for i in train]),
                donor=np.arange(len(d["donor"])) % 33,
            )

            def write():
                sha = prepare.save(p / "train.npz", d)
                (p / "receipt.json").write_text(
                    json.dumps({"fold": "original", "train": {"sha256": sha}})
                )

            write()
            encoder.load_training(Path(root), "original")
            d["ids"][0] = d["ids"][1]
            write()
            with self.assertRaises(ValueError):
                encoder.load_training(Path(root), "original")

    def test_pair_guard(self):
        r = {
            k: 1
            for k in (
                "version",
                "seed",
                "device",
                "split_compute",
                "training_sha256",
                "steps",
                "bags",
                "cells_per_bag",
                "torch_version",
                "source",
            )
        }
        r["initial"] = {"g": "a", "d": "b", "prior": "c"}
        score.check_pairs(
            {"pca": r, "raw": dict(r, initial=dict(r["initial"], d="wider"))}
        )
        with self.assertRaises(ValueError):
            score.check_pairs(
                {
                    "pca": r,
                    "jepa": dict(r, initial=dict(r["initial"], prior="different")),
                }
            )


class MetricsTests(unittest.TestCase):
    def test_equal_donor_weight(self):
        a = fixture()
        ref = mt.empirical(a)
        i = np.r_[np.arange(72), np.arange(9), np.arange(9)]
        for k in ("counts", "donor", "subtype"):
            a[k] = a[k][i]
        for k, x in mt.empirical(a).items():
            np.testing.assert_allclose(x, ref[k], atol=1e-12)
        blind = mt.empirical(a, pooled=True)
        np.testing.assert_array_equal(blind["profile"][0], blind["profile"][3])

    def test_paired_and_imbalanced(self):
        stage = np.repeat(np.arange(4), [7, 9, 14, 35])
        sq = np.array([4.0, 9.0, 16.0, 36.0])[stage][None, :]
        test = mt.paired_gain(sq, np.tile(sq * 0.81, (5, 1)), stage, n=99)
        for k in ("gain_pct", "lo", "hi"):
            self.assertAlmostEqual(test[k], 10.0)
        single = mt.paired_gain(sq[:, :4], sq[:, :4], np.arange(4))
        self.assertIsNone(single["lo"])
        self.assertAlmostEqual(single["gain_pct"], 0.0)
        with self.assertRaises(ValueError):
            mt.paired_gain(sq, sq[:, :5], stage)

    def test_distance_and_sign(self):
        x = np.array([[0.0, 1.0], [0.0, 1.0]], dtype=float)
        self.assertAlmostEqual(mt.distance(x, x, True), 0.0)
        self.assertAlmostEqual(mt.distance(x, x + 1), 1.0)
        genes = np.array(["CLEC5A", "G"])
        train = np.array([[1.0, 2.0], [2.0, 3.0], [3.0, 4.0], [4.0, 0.0]])
        same, effects = mt.gene_summary(
            np.stack([train] * 5), train, train, np.ones(2), genes
        )
        self.assertEqual(same["positive"], 5)
        self.assertEqual(same["top100_pair_agreement"], 1.0)
        self.assertEqual(same["contrast_seed_mse"], 0.0)
        self.assertEqual(same["top100_held_agreement"], 1.0)
        np.testing.assert_equal(effects, np.repeat(3.0, 5))
        with self.assertRaises(ValueError):
            mt.group_average(x, np.zeros(2))

    def test_stage_weight(self):
        group = np.repeat(np.arange(4), [1, 1, 1, 30])
        data = np.array([1, 1, 1, 13])[None, group]
        cols = {
            k: data
            for k in (
                "mse",
                "log_mse",
                "sd_mse",
                "zero_mae",
                "subtype_tv",
                "simulation_mse",
            )
        }
        self.assertAlmostEqual(mt.summarize(cols, group)["profile_rmse"], 2.0)

    def test_gate(self):
        genes = {
            (s, a): {"positive": 5, "seeds": 5, "contrast_seed_rms": 1.0}
            for s in ("original", "cv")
            for a in ("jepa", "pca")
        }
        c = {
            (s, a): {"gain_pct": 6.0, "lo": 2.0, "worst_stage_ratio": 0.95}
            for s in ("cv", "original")
            for a in ("observed", "pca", "recon")
        }
        self.assertTrue(mt.decision(c, genes)["advance"])
        for k, v in (("gain_pct", 4.99999), ("lo", 0.0), ("worst_stage_ratio", 1.06)):
            row = c["cv", "pca"]
            with patch.dict(row, {k: v}):
                self.assertFalse(mt.decision(c, genes)["advance"])
        with patch.dict(genes["original", "jepa"], positive=4):
            self.assertFalse(mt.decision(c, genes)["advance"])
        with patch.dict(c["cv", "observed"], gain_pct=0.0):
            self.assertFalse(mt.decision(c, genes)["advance"])


class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_warmup_and_freeze(self):
        data = fixture()
        z = encoder.coordinates(
            *(torch.from_numpy(data[k]) for k in ("counts", "mean", "sd"))
        )
        np.testing.assert_allclose(
            z.numpy(),
            (prepare.log_counts(data["counts"]) - data["mean"]) / data["sd"],
            atol=2e-6,
        )
        with patch.object(encoder, "WARMUP", 2):
            a, b = [
                encoder.fit(z, data["donor"], seed=7, arm=arm, steps=6)
                for arm in ("jepa", "recon")
            ]
        self.assertEqual(a["diagnostics"]["warm_hash"], b["diagnostics"]["warm_hash"])
        self.assertNotEqual(
            a["diagnostics"]["final_hash"], b["diagnostics"]["final_hash"]
        )
        net = encoder.make_net(64)
        net.load_state_dict(a["net"])
        rep = encoder.Frozen(net, a["center"], a["transform"])
        before = encoder.fingerprint(rep)
        rep(z.requires_grad_()).square().mean().backward()
        self.assertTrue(z.grad.abs().sum() > 0)
        self.assertTrue(
            all(p.grad is None and not p.requires_grad for p in net.parameters())
        )
        self.assertEqual(before, encoder.fingerprint(rep))

    def test_packed_transfer(self):
        torch.manual_seed(9)
        g = m.CountGenerator(torch.ones(64), torch.ones(64), zd=8)
        z = torch.randn(4, 8).requires_grad_()
        cond = torch.zeros(4, 7)
        libs = torch.ones(4, 5) * 30

        def evaluate(packed):
            torch.manual_seed(7)
            gen = torch.Generator().manual_seed(18)
            y = (
                hybrid.packed_rates(g, z, cond, libs, gen, torch.device("cpu"))
                if packed
                else g.rates(z, cond, 5, libs, gen)
            )
            grad = torch.autograd.grad(y.square().mean(), [z, *g.parameters()])
            return [y, *grad]

        for x, y in zip(evaluate(False), evaluate(True)):
            torch.testing.assert_close(x, y, atol=0, rtol=0)

    def test_registered_draws(self):
        self.assertEqual(
            m.streams("original", 0)["generator_init"], 6727698800517213560
        )
        data = fixture()
        x = predict.template(data, "0", 64)
        y = predict.template(data, "0", 128)
        for (seed, a), (other, b) in zip(x, y):
            self.assertEqual(seed, other)
            self.assertTrue(torch.equal(a, b))

    def test_real_update(self):
        data = fixture()
        dev = torch.device("cpu")
        fold = "original" if m.RELEASE == m.ORIGINAL else "0"
        arms = ("pca", "jepa") if fold == "original" else m.ARMS
        states = []
        for arm in arms:
            learner = (
                encoder.Frozen(encoder.make_net(64), torch.zeros(50), torch.eye(50))
                if arm in ("jepa", "recon")
                else None
            )
            with patch.dict(m.CELLS, {m.RELEASE: 4}):
                obs = m.Observations(data, arm, dev, learner)
            f = m.Fit(obs, fold, 0)
            states.append(f.initial)
            real, c, lib = obs.batch(np.random.default_rng(5))
            self.assertEqual(real.shape[1], 128 if arm == "raw" else 150)
            self.assertEqual(lib.shape, (m.BAGS[m.RELEASE], 4))
            self.assertFalse(c[:, [0, 1, 2, 4, 5, 6]].any())
            if fold != "original":
                self.assertTrue(
                    torch.equal(
                        torch.bincount((c[:, 3] * 3).long()), torch.full((4,), 16)
                    )
                )
            start = encoder.fingerprint(f.g)
            before = encoder.fingerprint(learner) if learner is not None else None
            d, g = f.step()
            self.assertTrue(torch.isfinite(d + g))
            self.assertTrue(all(x > 0 for x in f.gradients().values()))
            self.assertNotEqual(start, encoder.fingerprint(f.g))
            if learner is not None:
                self.assertEqual(before, encoder.fingerprint(learner))
            record = f.state()
            restored, prior = predict.reconstruct_models(
                record["g"], record["prior"], dev
            )
            self.assertEqual(encoder.fingerprint(restored), encoder.fingerprint(f.g))
            self.assertEqual(encoder.fingerprint(prior), encoder.fingerprint(f.prior))
            src, dest = [
                z.sample(12, generator=torch.Generator().manual_seed(307))
                for z in (f.prior.eval(), prior)
            ]
            for orig, replay in zip(src, dest):
                torch.testing.assert_close(orig, replay, atol=0, rtol=0)
            corrupt = record["prior"].copy()
            del corrupt[next(iter(corrupt))]
            with self.assertRaises(RuntimeError):
                predict.reconstruct_models(record["g"], corrupt, dev)
            self.assertTrue(all(torch.isfinite(x).all() for x in record["g"].values()))
        self.assertEqual(len({s["g"] for s in states}), 1)
        self.assertEqual(len({s["prior"] for s in states}), 1)
        self.assertEqual(states[0]["d"], states[1]["d"])


if __name__ == "__main__":
    unittest.main()
