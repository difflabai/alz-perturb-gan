"""Recompute final donor errors and pairwise gains outside the scoring code."""

import argparse
import csv
import itertools
from pathlib import Path

import numpy as np


def profiles(path):
    with np.load(path, allow_pickle=False) as data:
        x = data["counts"].astype(np.float64)
        library = np.maximum(x.sum(axis=1), 1)
        x = np.log1p((x / library[:, None]) * 10000)
        centers = np.stack(
            [x[data["donor"] == d].mean(axis=0) for d in range(len(data["ids"]))]
        )
        return (
            centers,
            data["stage"],
            data["ids"],
            data["genes"],
            data.get("sd", None),
        )


def compare(errors, labels):
    """Hold prediction fits fixed and pair resampling across every method."""
    rng = np.random.default_rng(20261224)
    table = np.column_stack(list(errors.values()))
    draws = np.zeros((20000, len(errors)))
    original = np.zeros(len(errors))
    for j in range(4):
        e = table[labels == j]
        if len(e) < 2 or not np.isfinite(e).all() or (e < 0).any():
            raise ValueError("Insufficient or invalid donor errors")
        original += e.mean(0) * 0.25
        draws += e[rng.integers(len(e), size=(20000, len(e)))].mean(1) * 0.25
    means = dict(zip(errors, np.sqrt(original), strict=True))
    comparisons = []
    for (i, model), (j, reference) in itertools.combinations(enumerate(errors), 2):
        lo, hi = np.percentile(
            100 * (1 - np.sqrt(draws[:, i] / draws[:, j])), [2.5, 97.5]
        )
        comparisons.append(
            {
                "model": model,
                "reference": reference,
                "gain_pct": 100 * (1 - means[model] / means[reference]),
                "lo": lo,
                "hi": hi,
                "people_improved": int((table[:, i] < table[:, j]).sum()),
                "donors": len(labels),
            }
        )
    return means, comparisons


def run(a):
    arrays = {k: [] for k in ("jepa", "raw", "pca", "recon", "observed", "pooled")}
    people, labels = [], []
    for f in ("0", "1", "2"):
        train, s, t_ids, genes, sd = profiles(a.inputs / f / "train.npz")
        hold, y, h_ids, order, _ = profiles(a.inputs / f / "hold.npz")
        if (
            not np.array_equal(genes, order)
            or set(t_ids).intersection(h_ids)
            or np.min(sd) <= 0
        ):
            raise ValueError("Invalid split")
        labels.extend(y)
        people.extend(h_ids)
        for arm, dst in arrays.items():
            if arm == "observed":
                pred = [np.stack([train[s == j].mean(0) for j in range(4)])]
            elif arm == "pooled":
                pred = [np.tile(train.mean(0), (4, 1))]
            else:
                pred = []
                for seed in range(5):
                    with np.load(
                        a.pred / f / f"{arm}-{seed}-3000.npz", allow_pickle=False
                    ) as z:
                        if (
                            z["seed"] != seed
                            or z["fold"] != f
                            or z["arm"] != arm
                            or z["step"] != 3000
                        ):
                            raise ValueError("Incorrect arm")
                        pred.append(np.mean(z["block_means"], axis=1, dtype=np.float64))
            delta = (np.stack(pred)[:, y, :] - hold) / sd
            dst.extend(np.mean(delta * delta, axis=(0, 2)))
    if (
        len(people) != 37
        or len(set(people)) != 37
        or list(np.bincount(labels)) != [4, 5, 9, 19]
    ):
        raise ValueError("Invalid held-out population")
    values, rows = compare(arrays, np.asarray(labels))
    with (a.scored / "results.csv").open() as src:
        wanted = {
            r["arm"]: float(r["profile_rmse"])
            for r in csv.DictReader(src)
            if r["study"] == "cv" and r["step"] in ("3000", "0")
        }
    if (
        set(values) != set(wanted)
        or max(abs(wanted[k] - v) for k, v in values.items()) > 1e-6
    ):
        raise ValueError("Primary score disagreement")
    with (a.scored / "comparisons.csv").open() as src:
        expected = {
            r["reference"]: r for r in csv.DictReader(src) if r["study"] == "cv"
        }
    for r in rows:
        if r["model"] == "jepa":
            q = expected[r["reference"]]
            if any(
                abs(r[k] - float(q[k])) > 1e-4
                for k in ("gain_pct", "lo", "hi", "people_improved")
            ):
                raise ValueError("Paired comparison disagreement")
    a.out.mkdir(parents=True, exist_ok=True)
    with (a.out / "pairs.csv").open("w", newline="") as stream:
        w = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("inputs", "pred", "scored", "out"):
        p.add_argument("--" + key, type=Path, required=True)
    run(p.parse_args())
