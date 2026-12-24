"""Measure information retained by masking and classifier transfer to real nuclei."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

import encoder
import predict
from metrics import SEED, group_average
from prepare import check, sha
from score import GROUPS, SEEDS, read_split, write_csv

# predict registers the hash-checked historical implementation.
from bench_core import TYPES  # isort: skip


def shift(donor, rng):
    """One false match per nucleus within donor, without fixed points."""
    out = np.empty_like(donor)
    for i in np.unique(donor):
        idx = rng.permutation(np.flatnonzero(donor == i))
        check(len(idx) > 1, "Singleton donor cannot supply a second nucleus")
        out[idx] = np.roll(idx, 1)
    check((donor == donor[out]).all() and (out != np.arange(len(out))).all(), "Pairing")
    return out


def representation(x, fold, apply, donor):
    """All arms see the same hidden entries and intra-donor comparisons."""
    seed = SEED + (100 if fold == "original" else int(fold))
    rng = np.random.default_rng(seed)
    g = torch.Generator().manual_seed(seed)
    actual = F.normalize(apply(x), dim=1)
    observations = []
    for _ in range(4):
        hidden = torch.rand(x.shape, generator=g) < encoder.MASK
        masked = F.normalize(apply(x.masked_fill(hidden, 0.0)), dim=1)
        correct = torch.sum(masked * actual, dim=1).numpy()
        wrong = torch.sum(masked * actual[shift(donor, rng)], dim=1).numpy()
        observations.append(
            np.stack([correct, wrong, correct - wrong, correct > wrong], 1)
        )
    by_donor = group_average(np.mean(observations, 0), donor, len(np.unique(donor)))
    check(np.isfinite(by_donor).all(), "Nonfinite embeddings")
    return dict(zip(("same_cell", "other_cell", "gap", "closer"), by_donor.mean(0)))


def classify(true, predicted, donor):
    n = len(TYPES)
    check(
        true.shape == predicted.shape == donor.shape
        and all(v.min() >= 0 and v.max() < n for v in (true, predicted)),
        "Bad classes",
    )
    cm = np.bincount(n * true.astype(int) + predicted, minlength=n * n).reshape(n, n)
    people = len(np.unique(donor))
    same = group_average(true == predicted, donor, people)
    observed = group_average(np.eye(n)[true], donor, people)
    inferred = group_average(np.eye(n)[predicted], donor, people)
    tv = np.abs(observed - inferred).sum(1) / 2
    return cm, same, tv


def classification_summary(fold, observations):
    cm = np.sum([c for c, _, _ in observations], 0)
    accuracy, tv = (np.concatenate([v[k] for v in observations]) for k in (1, 2))
    support = cm.sum(1)
    present = support > 0
    recall = np.divide(np.diag(cm), support, where=present, out=np.zeros(len(cm)))
    values = {
        "fold": fold,
        "cells": int(cm.sum()),
        "donors": len(accuracy),
        "accuracy": float(np.trace(cm) / cm.sum()),
        "mean_donor_accuracy": float(accuracy.mean()),
        "macro_recall": float(recall[present].mean()),
        "mean_donor_tv": float(tv.mean()),
    }
    for i, key in enumerate(TYPES):
        values["recall_" + key] = float(recall[i]) if present[i] else None
    return values


def standard(data, train):
    raw, mean, sd = [
        torch.from_numpy(x) for x in (data["counts"], train["mean"], train["sd"])
    ]
    return encoder.coordinates(raw, mean, sd)


@torch.no_grad()
def probe(train, held, digest, fold, enc, seeds):
    x = standard(train, train)
    z = standard(held, train)
    w = torch.from_numpy(train["W"] / train["pc_sd"])
    first = representation(z, fold, lambda a: a @ w, held["donor"])
    rows = [dict(fold=fold, arm="pca", seed=None, donors=len(held["stage"]), **first)]
    for s in seeds:
        controls = {}
        for arm in ("jepa", "recon"):
            path = encoder.name(enc, fold, arm, s)
            model = encoder.restore(path, digest, fold, arm, s)
            q = torch.load(path, weights_only=True, map_location="cpu")
            m = q["diagnostics"]
            controls[arm] = m
            t = model(x).double()
            gram = t.T @ t / len(t)
            error = float((gram - torch.eye(t.shape[1])).abs().max())
            check(
                error < 1e-3 and float(t.mean(0).abs().max()) < 1e-3, "Whitening check"
            )
            stat = representation(z, fold, model, held["donor"])
            rows.append(
                dict(
                    fold=fold,
                    arm=arm,
                    seed=s,
                    donors=len(held["stage"]),
                    **stat,
                    effective_rank=m["effective_rank"],
                    min_variance=m["min_variance"],
                    max_variance=m["max_variance"],
                    whitening_max_abs_error=error,
                    seconds=m["seconds"],
                    checkpoint_sha256=sha(path),
                    masked_mse=m["curve"][-1][1],
                    prediction_distance=m["curve"][-1][2],
                )
            )
        a, b = controls["jepa"], controls["recon"]
        check(
            a["init_hash"] == b["init_hash"]
            and a["warm_hash"] == b["warm_hash"]
            and a["final_hash"] != b["final_hash"],
            "Unpaired training",
        )
    return rows


def run(inputs, enc, pred, out, folds, seeds, only_classifier):
    torch.set_num_threads(1)
    out.mkdir(parents=True, exist_ok=True)
    rows, observed = [], {}
    for fold in folds:
        train, held, digest = read_split(inputs, fold)
        clf = predict.classifier(train, digest, pred / fold / "classifier.pt")
        pcs = (standard(held, train).numpy() @ train["W"]) / train["pc_sd"]
        observed[fold] = classify(held["subtype"], clf.predict(pcs), held["donor"])
        if not only_classifier:
            rows.extend(probe(train, held, digest, fold, enc, seeds))
        print(f"Diagnostics completed for {fold}", flush=True)
    reports = [classification_summary(f, [observed[f]]) for f in folds]
    if set(GROUPS["cv"]) <= set(folds):
        reports.append(
            classification_summary("cv", [observed[f] for f in GROUPS["cv"]])
        )
    write_csv(out / "classifier.csv", reports)
    if rows:
        write_csv(out / "masking.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("inputs", "enc", "pred", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--folds", nargs="+", default=["original", "0", "1", "2"])
    p.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    p.add_argument("--only-classifier", action="store_true")
    run(**vars(p.parse_args()))
