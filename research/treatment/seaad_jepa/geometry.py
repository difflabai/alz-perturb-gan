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
from prepare import array_file, check, log_counts, sha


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
        result[a] = basis(net.net[0].weight.detach().cpu().numpy().T), net
    return result


def moments(x):
    """Mean and population SD on the cell axis."""
    return np.stack(
        [x.mean(-2, dtype=np.float64), x.std(-2, dtype=np.float64)], axis=-2
    )


def donor_moments(x, donor):
    return np.stack([moments(x[donor == i]) for i in range(len(set(donor)))])


def features(x, net):
    if net is None:
        return x
    if isinstance(net, np.ndarray):
        return x @ net
    return net(torch.as_tensor(x, dtype=torch.float32)).numpy()


@torch.inference_mode()
def study(args, kind, records):
    folds = score.GROUPS[kind]
    steps = score.STEPS[kind]
    arms = score.MANIFEST[kind]
    errors = defaultdict(lambda: np.zeros(4))
    counts = defaultdict(lambda: np.zeros(7))
    feature_errors = defaultdict(lambda: np.zeros(3))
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
        x = (log_counts(a["counts"]) - a["mean"]) / a["sd"]
        z = (log_counts(b["counts"]) - a["mean"]) / a["sd"]
        for s in score.SEEDS:
            maps = dict(pca=(pca, a["W"] / a["pc_sd"]), **spaces[s])
            maps.update(
                {
                    name + "_other": q
                    for name, q in spaces[(s + 1) % len(spaces)].items()
                }
            )
            observers = {key: net for key, (_, net) in maps.items()}
            observers["genes"] = None
            refs = {}
            for key, net in observers.items():
                train_m = donor_moments(features(x, net), a["donor"])
                refs["train", key] = mt.group_average(train_m, a["stage"])
                refs["held", key] = donor_moments(features(z, net), b["donor"])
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
                    probes = (t["probe"] - a["mean"]) / a["sd"]
                    sim = {
                        key: moments(features(probes, net))
                        for key, net in observers.items()
                    }
                    for goal, delta, weights in [
                        ("held", (y[stage] - held) / a["sd"], wt / nseed),
                        (
                            "train",
                            (y - train) / a["sd"],
                            np.ones(4) / (4 * len(folds) * nseed),
                        ),
                    ]:
                        for name, value in sim.items():
                            pred = value[stage] if goal == "held" else value
                            sq = (pred - refs[goal, name]) ** 2
                            feature_errors[arm, step, goal, name] += np.r_[
                                weights.sum(), weights @ sq.mean(-1)
                            ]
                        for name, (q, _) in maps.items():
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
    scores = []
    for (arm, step, target, space), (weight, m, v) in feature_errors.items():
        check(
            abs(weight - 1) < 1e-10 and np.isfinite([m, v]).all(), "Moments weighting"
        )
        scores.append(
            {
                "study": kind,
                "arm": arm,
                "step": step,
                "target": target,
                "space": space,
                "mean_rmse": m**0.5,
                "spread_rmse": v**0.5,
            }
        )
    return rows, qc, scores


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
    rows, qc, features_table = [], [], []
    for kind in score.GROUPS:
        x, z, table = study(args, kind, records)
        features_table.extend(table)
        rows.extend(x)
        qc.extend(z)
    for r in rows:
        if r["target"] == "held":
            e = expected[r["study"], r["arm"], r["step"]]
            check(abs(r["full_mse"] - e**2) < 1e-10, "Reconstruction of original score")
    args.out.mkdir(exist_ok=True, parents=True)
    score.write_csv(args.out / "projection.csv", rows)
    score.write_csv(args.out / "coverage.csv", qc)
    score.write_csv(args.out / "coordinates.csv", features_table)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("inputs", "enc", "pred", "scored", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    run(p.parse_args())
