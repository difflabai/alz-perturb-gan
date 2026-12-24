"""Exercise the end-to-end scoring and public decision audit on artificial profiles.

Only fit receipts, donor records and saved generator samples are replaced.
No real observations or GPU are needed.
"""

from __future__ import annotations

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import metrics as mt
import public_tables as export
import score
import stages
import verify


def fake_split():
    labels = np.repeat(np.arange(4), [4, 5, 9, 19])
    all_ids = np.arange(len(labels))
    sections = [np.array_split(np.flatnonzero(labels == s), 3) for s in range(4)]
    test = {str(i): np.concatenate([q[i] for q in sections]) for i in range(3)}
    test["original"] = np.array([q[0][0] for q in sections])
    rng = np.random.default_rng(98765)
    x = rng.poisson(1.5, (len(labels), 3, 16)).astype("f")
    x[:, :, 0] += labels[:, None]
    x[:, :, 1] += 1

    def records(ids):
        counts = x[ids].reshape(-1, 16)
        return {
            "ids": ids,
            "counts": counts,
            "donor": np.repeat(np.arange(len(ids)), 3),
            "genes": np.array(["CLEC5A"] + [f"g{n}" for n in range(15)]),
            "stage": labels[ids],
            "subtype": np.arange(len(counts)) % 6,
            "sd": np.ones(16),
        }

    return {
        k: (records(np.setdiff1d(all_ids, v)), records(v), f"mock-{k}")
        for k, v in test.items()
    }


def fit(_, fold, arm, s, digest):
    version = "0.9.7" if fold == "original" else "0.20.0"
    total = 20000 if fold == "original" else 3000
    return {
        "version": version,
        "seed": s,
        "arm": arm,
        "fold": fold,
        "training_sha256": digest,
        "device": "cpu",
        "split_compute": False,
        "steps": total,
        "bags": 8,
        "cells_per_bag": 3,
        "torch_version": "synthetic",
        "source": {},
        "seconds": 1.0,
        "peak_mib": 0,
        "initial": {"g": f"g{s}", "prior": f"p{s}", "d": f"d{s}"},
        "gradients": {"generator": 0.1, "theta": 0.2},
        "encoder_sha256": f"{fold}-{arm}-{s}" if arm in ("jepa", "recon") else None,
        "weights": {f"step-{i}.pt": "mock" for i in (total // 4, total // 2, total)},
    }


def prediction(_, fold, arm, s, step, digest, *args):
    rng = np.random.default_rng(int(step) + s + sum(map(ord, arm)))
    x = rng.uniform(1, 4, size=(4, 7, 16))
    x[3, :, 0] += 1.5
    return {
        "profile": x.mean(1),
        "second": (x * x).mean(1),
        "zero": (x == 0).mean(1),
        "mixture": np.full((4, 6), 1 / 6),
        "probe": x,
        "clec_sums": np.zeros((4, 6)),
        "cells_per_stage": 7,
        "arm": arm,
        "seed": s,
        "step": step,
        "fold": fold,
        "training": digest,
    }


def loader(path):
    fold = path.parent.name
    arm, s, step = path.stem.split("-")
    return prediction(None, fold, arm, int(s), int(step), f"mock-{fold}")


class AuditTests(unittest.TestCase):
    def test_aggregate_filter(self):
        row = {
            "donor_id": "private",
            "status": "irrelevant",
            "fold": "0",
            "arm": "raw",
            "profile_rmse": ".35",
        }
        fields = "fold arm profile_rmse"
        public = export.project([row], fields)[0]
        self.assertEqual(set(public), set(fields.split()))
        for k, v in [("fold", "person7"), ("arm", "private"), ("profile_rmse", "nan")]:
            with self.assertRaises(ValueError):
                export.project([{**row, k: v}], fields)
        for name in ("seeds", "folds"):
            self.assertFalse(
                set(export.TABLES["scored"][name].split()) & set(verify.STAGES)
            )

    def test_pipeline_and_corruption(self):
        people = fake_split()
        with (
            tempfile.TemporaryDirectory() as directory,
            contextlib.redirect_stdout(io.StringIO()),
        ):
            root = Path(directory)
            args = SimpleNamespace(
                archive_only=False,
                inputs=root,
                models=root,
                pred=root,
                device="cpu",
                out=root,
            )

            def read(_, fold):
                return people[fold]

            with (
                patch.object(mt, "N_PROBE", 4),
                patch.object(score, "read_split", read),
                patch.object(score, "read_fit", fit),
                patch.object(score, "prediction", prediction),
                patch.object(stages, "read_split", read),
                patch.object(stages, "array_file", loader),
            ):
                score.score(args)
                stages.run(root, root, root, root)
            rows = [
                {
                    "fold": f,
                    "arm": arm,
                    "seed": s,
                    "checkpoint_sha256": f"{f}-{arm}-{s}",
                    "whitening_max_abs_error": 1e-6,
                }
                for f in people
                for arm in ("pca", "jepa", "recon")
                for s in ([None] if arm == "pca" else range(5))
            ]
            score.write_csv(root / "masking.csv", rows)
            verify.benchmark(root)
            for subdir in ("scored", "stages"):
                for name, spec in export.TABLES[subdir].items():
                    if name == "training":
                        continue
                    table = export.project(verify.read(root, name), spec)
                    score.write_csv(root / (name + ".csv"), table)
            verify.benchmark(root)
            gate = root / "decision.json"
            correct = gate.read_text()
            outcome = json.loads(correct)
            outcome["advance"] = not outcome["advance"]
            gate.write_text(json.dumps(outcome))
            with self.assertRaisesRegex(ValueError, "Decision"):
                verify.benchmark(root)
            gate.write_text(correct)
            seeds = verify.read(root, "seeds")
            score.write_csv(root / "seeds.csv", seeds[1:])
            with self.assertRaisesRegex(ValueError, "Incomplete seed"):
                verify.benchmark(root)
            seeds[0]["profile_rmse"] = 0
            score.write_csv(root / "seeds.csv", seeds)
            with self.assertRaisesRegex(ValueError, "Per-seed pooling"):
                verify.benchmark(root)


if __name__ == "__main__":
    unittest.main()
