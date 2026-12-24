"""Exploratory first-layer error decomposition and gene-detection diagnostics."""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

import encoder
import metrics as mt
import score
from prepare import array_file, check, sha


def basis(columns):
    """Return an orthonormal basis for the column space of a full-rank map."""
    x = np.asarray(columns, dtype=np.float64)
    check(x.ndim == 2 and x.shape[0] > x.shape[1] > 0, "Expected a compression")
    q, r = np.linalg.qr(x, mode="reduced")
    check(np.linalg.cond(r) < 1e8 and np.allclose(q @ r, x), "Singular projection")
    return q


def split_error(difference, q):
    x = np.asarray(difference, dtype=np.float64)
    projection = (x @ q) @ q.T
    missing = x - projection
    check(np.allclose(missing @ q, 0, atol=1e-10), "Failed orthogonality")
    v = np.column_stack([(a**2).mean(-1) for a in (x, projection, missing)])
    check(np.allclose(v[:, 0], v[:, 1:].sum(1), rtol=1e-10, atol=1e-13), "Error sum")
    return v


def detection(rows, interval):
    low, high = interval
    x = np.count_nonzero(rows, axis=-1)
    return np.stack([x, x < low, x > high], axis=-1).astype(np.float64)


def add_counts(out, name, stats, weights):
    _n, below, above = stats.sum(0)
    out[name] += np.r_[len(stats), below, above, weights.sum(), weights @ stats]


def layers(root, fold, seed, digest, records):
    result = {}
    for a in ("jepa", "recon"):
        file = encoder.name(root, fold, a, seed)
        # There was no historical reconstruction GAN, only the encoder.
        if (fold, a, seed) in records:
            check(sha(file) == records[fold, a, seed], "Wrong encoder")
        net = encoder.restore(file, digest, fold, a, seed)
        result[a] = basis(net.net[0].weight.detach().cpu().numpy().T)
    return result


def study(args, kind, records):
    folds = score.GROUPS[kind]
    steps = score.STEPS[kind]
    arms = score.MANIFEST[kind]
    errors = defaultdict(lambda: np.zeros(4))
    counts = defaultdict(lambda: np.zeros(7))
    all_stages = np.concatenate(
        [score.read_split(args.inputs, f)[1]["stage"] for f in folds]
    )
    sizes = np.bincount(all_stages)
    for fold in folds:
        a, b, digest = score.read_split(args.inputs, fold)
        pca = basis(a["W"])
        spaces = [layers(args.enc, fold, s, digest, records) for s in score.SEEDS]
        bounds = np.quantile(
            np.count_nonzero(a["counts"], axis=1), [0.01, 0.99], method="nearest"
        )
        train = mt.empirical(a)["profile"]
        held = mt.donor_profiles(b)["profile"]
        stage = b["stage"]
        wt = 1 / (4 * sizes[stage])
        group_wt = np.bincount(stage, weights=wt)
        cells = b["donor"]
        cell_wt = wt[cells] / np.bincount(cells)[cells]
        add_counts(counts, ("held", 0), detection(b["counts"], bounds), cell_wt)
        for s in score.SEEDS:
            maps = dict(pca=pca, **spaces[s])
            maps.update(
                {
                    name + "_other": q
                    for name, q in spaces[(s + 1) % len(spaces)].items()
                }
            )
            for arm in arms:
                for step in steps:
                    t = array_file(args.pred / fold / f"{arm}-{s}-{step}.npz")
                    check(
                        t["training"] == digest
                        and t["arm"] == arm
                        and t["step"] == step
                        and t["fold"] == fold
                        and t["seed"] == s
                        and t["probe"].shape == (4, 512, 2000),
                        "Misaligned probe",
                    )
                    nseed = len(score.SEEDS)
                    y = t["profile"]
                    info = detection(t["probe"], bounds).reshape(-1, 3)
                    add_counts(
                        counts,
                        (arm, step),
                        info,
                        np.repeat(group_wt / (nseed * 512), 512),
                    )
                    for goal, delta, weights in [
                        ("held", (y[stage] - held) / a["sd"], wt / nseed),
                        (
                            "train",
                            (y - train) / a["sd"],
                            np.ones(4) / (4 * len(folds) * nseed),
                        ),
                    ]:
                        for name, q in maps.items():
                            errors[arm, step, goal, name] += np.r_[
                                weights.sum(), weights @ split_error(delta, q)
                            ]
    rows = []
    for (arm, step, goal, name), (w, full, inside, outside) in errors.items():
        check(
            abs(w - 1) < 1e-10 and abs(full - inside - outside) < 1e-10,
            "Profile weighting",
        )
        rows.append(
            {
                "study": kind,
                "arm": arm,
                "step": step,
                "target": goal,
                "space": name,
                "full_mse": full,
                "inside_mse": inside,
                "outside_mse": outside,
            }
        )
    qc = []
    for (arm, step), (n, below, above, w, mean, low, high) in counts.items():
        check(abs(w - 1) < 1e-10, "Detection weighting")
        qc.append(
            {
                "study": kind,
                "arm": arm,
                "step": step,
                "cells": int(n),
                "below": int(below),
                "above": int(above),
                "mean_genes": mean,
                "frac_below": low,
                "frac_above": high,
            }
        )
    return rows, qc


def run(args):
    torch.set_num_threads(1)
    with (args.scored / "training.csv").open() as src:
        records = {
            (r["fold"], r["arm"], int(r["seed"])): r["encoder_sha256"]
            for r in csv.DictReader(src)
        }
    with (args.scored / "results.csv").open() as src:
        expected = {
            (r["study"], r["arm"], int(r["step"])): float(r["profile_rmse"])
            for r in csv.DictReader(src)
        }
    rows, qc = [], []
    for kind in score.GROUPS:
        x, z = study(args, kind, records)
        rows.extend(x)
        qc.extend(z)
    for r in rows:
        if r["target"] == "held":
            e = expected[r["study"], r["arm"], r["step"]]
            check(abs(r["full_mse"] - e**2) < 1e-10, "Reconstruction of original score")
    args.out.mkdir(exist_ok=True, parents=True)
    score.write_csv(args.out / "projection.csv", rows)
    score.write_csv(args.out / "coverage.csv", qc)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("inputs", "enc", "pred", "scored", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    run(p.parse_args())
