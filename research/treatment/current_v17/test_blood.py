"""Small independent checks on training isolation, denominators and clinical decisions."""

import json
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

import blood_axes as axes
import blood_data as data
import blood_fit as fit
import blood_validate as score

B = Path(__file__).resolve().parent / "blood"


def table(name):
    return pd.read_csv(B / (name + ".csv"), float_precision="round_trip")


class Blood(unittest.TestCase):
    def test_held_samples_do_not_change_training(self):
        x = np.random.default_rng(9).normal(size=(48, 330))
        genes = np.array([str(i) for i in range(x.shape[1])])
        y = np.arange(len(x)) % 2
        tested = []
        for fold, size, train, test in fit.subsets(y, 56815):
            existing = fit.space(x, y, genes, train, test, "trial")
            held = x.copy()
            held[test, :50] *= 1e6
            other = fit.space(
                held,
                y ^ np.isin(np.arange(len(y)), test).astype(int),
                genes,
                train,
                test,
                "trial",
            )
            self.assertEqual(existing.signature(), other.signature())
            self.assertEqual(len(train), 32 if size == "full" else 16)
            if size == "full":
                tested.extend(test)
            with self.assertRaises(ValueError):
                fit.space(x, y, genes, np.r_[train, test[0]], test, "trial")
        self.assertEqual(sorted(tested), list(range(len(x))))
        with self.assertRaisesRegex(ValueError, "Reserved"):
            data.training(data.EVAL, None)

    def test_rows_and_score_sign(self):
        x = np.array([[1.0, 4.0, 1.0, 3.0], [0.0, 3.0, 1.0, 2.0]])
        np.testing.assert_array_equal(data.rank(x)[0], [0.375, 1.0, 0.375, 0.75])
        np.testing.assert_array_equal(
            data.rank(x), data.rank(x * np.array([[23.0], [0.4]]) + 128)
        )
        np.testing.assert_allclose(axes.unit(x), axes.unit(x + 10))
        with self.assertRaises(ValueError):
            axes.unit(np.ones((1, 8)))
        a = pd.DataFrame(x)
        with self.assertRaisesRegex(ValueError, "Mismatched"):
            score.test(a, pd.Series([0, 1], index=[1, 0]), None, "toy")
        with self.assertRaisesRegex(ValueError, "repeated"):
            score.test(a.set_axis([0, 0]), [0, 1], None, "toy")

    def test_paired_resampling(self):
        y = np.array([0, 1, 1, 0, 0, 1, 0, 1])
        x = np.array([[1, 5, 3, 7, 5, 4, 3, 4], [1, 2, 2, 7, 1, 8, 7, 8]], float).T
        draws = score.draws(y)
        np.testing.assert_array_equal(y[draws].sum(1), 4)
        for binary in [True, False]:
            got = score.discrimination(x, y, draws[:12], binary)
            for j, ids in enumerate(draws[:12]):
                calc = (
                    roc_auc_score if binary else lambda a, b: spearmanr(a, b).statistic
                )
                expected = [calc(y[ids], v[ids]) for v in x.T]
                np.testing.assert_allclose(got[:, j], expected, atol=1e-13)
        np.testing.assert_allclose(
            score.discrimination(np.ones_like(x), y, draws[:1], True), 0.5
        )

    def test_every_fit(self):
        manifest = json.loads((B / "models.json").read_text())
        self.assertEqual(manifest["version"], "0.19.0")
        self.assertEqual(manifest["arm"], "v21-mixed")
        self.assertEqual(manifest["wheel"], fit.WHEEL_SHA256)
        self.assertEqual(len(manifest["attempts"]), 12 * len(data.TRAIN))
        for folder, lock in (
            (B, manifest),
            (B / "subsets", json.loads((B / "subsets/lock.json").read_text())),
        ):
            attempts = lock["attempts"]
            tracking = pd.read_csv(folder / "tracking.csv")
            keys = ["train", "fold", "size", "seed", "updates"]
            self.assertFalse(tracking.duplicated(keys).any())
            self.assertEqual(len(tracking), len(attempts) * 3)
            self.assertTrue(np.isfinite(tracking.retained).all())
            for k, v in lock["sha256"].items():
                self.assertEqual(data.cd.stamp(B.parent / k), v, k)
            for name, run in attempts.items():
                self.assertEqual(run["status"], "completed")
                path = folder / "models" / name
                if "sha256" in run:
                    self.assertEqual(data.cd.stamp(path), run["sha256"])
                with np.load(path, allow_pickle=False) as state:
                    self.assertEqual(state["release"].item(), "0.19.0")
                    self.assertEqual(state["arm"].item(), "v21-mixed")
                    for step in (750, 1500, 3000):
                        np.testing.assert_array_equal(
                            state[f"counts_{step}"], [32 * step] * 2
                        )
                        self.assertEqual(state[f"support_{step}"].shape, (2, 64, 8))
            self.assertEqual(len(attempts), 12 if folder != B else 12 * len(data.TRAIN))
        a = axes.frozen()
        self.assertTrue(a.index.is_unique)
        self.assertEqual(
            len(a), {"copd": 5077, "osteo": 7818, "alz": 10830}[data.STUDY]
        )
        for n in data.TRAIN:
            for size in ["full", "half"]:
                u = a.filter(regex=f"^{n}_{size}_")
                np.testing.assert_allclose(
                    u[f"{n}_{size}_generated"],
                    u.filter(like="_seed_").mean(axis=1),
                    atol=1e-12,
                )
                z = table("validation")
                for _, part in z[(z.train == n) & (z["size"] == size)].groupby(
                    "method"
                ):
                    self.assertEqual(sum(part.n_test), sum(data.NTRAIN[n]))
                    self.assertEqual(sum(part.cases), data.NTRAIN[n][1])
                    self.assertEqual(set(part.fold), {0, 1, 2})

    def test_external_decision(self):
        t, delta = table("outside"), table("paired")
        selected = t[t["check"] == score.PRIMARY].set_index(
            "method", verify_integrity=True
        )
        self.assertEqual(
            set(selected.n), {{"copd": 67, "osteo": 42, "alz": 52}[data.STUDY]}
        )
        for n in data.TRAIN:
            model = selected.loc[f"{n}_full_generated"]
            neutral = 0 if data.STUDY == "copd" else 0.5
            self.assertLess(model.low, neutral)
            self.assertGreater(model.high, neutral)
            pair = delta[delta.train == n]
            self.assertEqual(set(pair.competitor), {"direct", "projected", "complete"})
            for row in pair.itertuples():
                self.assertAlmostEqual(
                    row.difference,
                    model.estimate
                    - selected.loc[f"{n}_full_{row.competitor}", "estimate"],
                )
                self.assertLess(row.low, 0)
                self.assertGreater(row.high, 0)
        decisions = score.verdict(t, delta)
        pd.testing.assert_frame_equal(decisions, table("transfer"))
        self.assertFalse(decisions[["external", "added_value"]].to_numpy().any())


if __name__ == "__main__":
    unittest.main()
