"""Match the mixed-model training logs to immutable checkpoints, without donor data."""

import argparse
import csv
import io
import json
from pathlib import Path

import numpy as np

import active_release as active
import active_train as benchmark
from context_data import HERE, D, stamp

TISSUE = {"alz": "Older brain", "copd": "Whole lung", "osteo": "Bone formation"}[D]
OUT = HERE / "active_models.csv"


def models():
    for arm in benchmark.ARMS_CURRENT:
        for fold in benchmark.saved.prev.FOLDS:
            for seed in benchmark.SEEDS:
                yield (
                    "Benchmark",
                    arm,
                    fold,
                    seed,
                    benchmark.saved.file(arm, fold, seed),
                )
    for seed in benchmark.SEEDS:
        arm = "v21-mixed"
        if D == "osteo":
            import formation_profiles as bone

            for fold, *_ in bone.f.jobs():
                if fold.endswith("-16"):
                    yield TISSUE, arm, fold, seed, bone.f.path(fold, seed)
        elif D == "copd":
            import lung_fit as lung

            for fold in lung.ld.FOLDS:
                yield TISSUE, arm, fold, seed, lung.path(arm, fold, seed)
        elif D == "alz":
            import shared_fit as brain

            for fold in brain.FOLDS:
                yield TISSUE, arm, fold, seed, brain.path(brain.OLDER, fold, seed)
        else:
            raise ValueError("Unknown study")


def reports(path):
    rows = {}
    for line in path.read_text().splitlines():
        if line.startswith('{"arm":'):
            rec = json.loads(line)
            if rec["checkpoint"] in rows:
                raise ValueError("Repeated checkpoint")
            rows[rec["checkpoint"]] = rec
    return rows


def run(check, logs):
    active.configuration()
    if not logs and not check:
        raise ValueError("Require actual fit logs to write results")
    data = (
        {}
        if not logs
        else {
            name: reports(p)
            for name, p in zip(["Benchmark", TISSUE], logs, strict=True)
        }
    )
    rows = []
    for study, arm, fold, seed, path in models():
        sig = stamp(path)
        with np.load(path, allow_pickle=False) as state:
            attrs = {
                "arm": arm,
                "fold": fold,
                "seed": seed,
                "release": active.TRAINED,
                "wheel_sha256": active.TRAINED_WHEEL,
                "status": "completed",
            }
            if any(state[k].item() != v for k, v in attrs.items()):
                raise ValueError("Changed stored model")
            omit = {
                "release",
                "wheel_sha256",
                "arm",
                "fold",
                "seed",
                "training_sha256",
                "sample_sha256",
                "resolution",
            }
            n = len(set(state.files) - omit)
            if n != 16:
                raise ValueError("Missing fields")
        rec = {
            "arm": arm,
            "seed": seed,
            "fold": fold,
            "release": active.RELEASE,
            "wheel": active.WHEEL_SHA256,
            "reference": active.TRAINED,
            "checkpoint": sig,
            "fields": n,
        }
        if logs and data[study].pop(sig, None) != rec:
            raise ValueError("Training receipt mismatch")
        rows.append(dict(study=study, path=str(path.relative_to(HERE)), **rec))
    if (
        any(data.values())
        or len(rows) != (22 if D == "osteo" else 18)
        or len({r["checkpoint"] for r in rows}) != len(rows)
    ):
        raise ValueError("Unexpected benchmark")
    s = io.StringIO(newline="")
    writer = csv.DictWriter(s, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    if check:
        if s.getvalue().encode() != OUT.read_bytes():
            raise ValueError("Changed receipts")
    else:
        OUT.write_text(s.getvalue())
    print(
        D,
        len(rows),
        "matched checkpoints",
        sum(r["fields"] for r in rows),
        "fitted fields",
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--logs", nargs=2, type=Path, metavar=("BENCHMARK", "TISSUE"))
    run(**vars(ap.parse_args()))
