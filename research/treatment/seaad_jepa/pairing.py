"""Measure within-cell matching with disjoint measured counts and fixed encoders."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

import encoder as e
from metrics import N_BOOT, SEED, group_average
from prepare import check
from score import GROUPS, SEEDS, read_split, write_csv

ROLES = ("pca", "recon", "shuffled", "jepa")
REPEATS = 4


def match(total, donor, subtype, eligible, rng):
    """Use adjacent library totals within each donor and subtype."""
    pairs = []
    for d in np.unique(donor):
        for t in np.unique(subtype):
            keep = np.flatnonzero(eligible & (d == donor) & (t == subtype))
            if len(keep) < 2:
                continue
            order = rng.permutation(keep)
            order = order[: 2 * (len(order) // 2)]
            increasing = order[np.argsort(total[order], kind="stable")]
            pairs.append(increasing.reshape(-1, 2))
    check(len(pairs) > 0, "No eligible pairs")
    rows = np.concatenate(pairs).ravel()
    check(len(set(rows)) == len(rows) and eligible[rows].all(), "Invalid cell match")
    check(
        (np.diff(donor[rows].reshape(-1, 2)) == 0).all()
        and (np.diff(subtype[rows].reshape(-1, 2)) == 0).all(),
        "Wrong cell types",
    )
    return rows


def halve(raw, rng):
    check(
        raw.ndim == 2 and raw.min() >= 0 and np.array_equal(raw, raw.astype(np.int32)),
        "Invalid counts",
    )
    first = np.zeros_like(raw)
    nonzero = raw > 0
    first[nonzero] = rng.binomial(raw[nonzero].astype(np.int32), 0.5)
    second = raw - first
    return first, second


def score_pair(a, b, people, n):
    """Each row's own mate competes against the adjacent partner's other half."""
    check(
        len(people) % 2 == 0 and a.shape == b.shape and len(people) == len(a),
        "Bad pair size",
    )
    x, y = (F.normalize(z, dim=1) for z in (a, b))
    own = (x * y).sum(1).numpy()
    alt = (x * y.view(-1, 2, y.shape[1]).flip(1).reshape_as(y)).sum(1).numpy()
    gap = own - alt
    values = np.stack([(gap > 0) + 0.5 * (gap == 0), gap, own, alt], 1)
    check(np.isfinite(values).all(), "Nonfinite features")
    return group_average(values, people, n)


def learners(train, enc, control, digest, fold, unwhitened=False):
    w = torch.from_numpy(train["W"] if unwhitened else train["W"] / train["pc_sd"])
    yield ("pca", None), lambda z: z @ w
    for role in ROLES[1:]:
        for s in SEEDS:
            path = e.name(control if role == "shuffled" else enc, fold, role, s)
            net = e.restore(path, digest, fold, role, s)
            if role == "shuffled":
                q = torch.load(path, map_location="cpu", weights_only=True)
                check(
                    q["original_sha256"] == e.sha(e.name(enc, fold, "jepa", s))
                    and q["diagnostics"]["changed"] == (e.STEPS - e.WARMUP) * e.BATCH,
                    "Control identity",
                )
            if unwhitened:
                yield (role, s), lambda z, net=net: net.net(z) - net.center
            else:
                yield (role, s), net
    replay = e.restore(e.name(control, fold, "replay", 0), digest, fold, "replay", 0)
    original = e.restore(e.name(enc, fold, "jepa", 0), digest, fold, "jepa", 0)
    check(
        e.fingerprint(replay) == e.fingerprint(original), "Independent replay differs"
    )


@torch.no_grad()
def score_fold(inputs, enc, control, fold, unwhitened=False):
    train, test, digest = read_split(inputs, fold)
    nets = dict(learners(train, enc, control, digest, fold, unwhitened))
    rng = np.random.default_rng(SEED + int(fold))
    records = {key: [] for key in nets}
    depths = test["counts"].sum(1)
    stats = {
        "fold": fold,
        "donors": len(test["stage"]),
        "nuclei": len(depths),
        "repeats": REPEATS,
        "opportunities": REPEATS * len(depths),
        "empty_views": 0,
        "matched": 0,
    }
    for _ in range(REPEATS):
        a, b = halve(test["counts"], rng)
        eligible = (a.sum(1) > 0) & (b.sum(1) > 0)
        stats["empty_views"] += int((~eligible).sum())
        ix = match(depths, test["donor"], test["subtype"], eligible, rng)
        stats["matched"] += len(ix)
        d = test["donor"][ix]
        mean, sd = [torch.from_numpy(train[k]) for k in ("mean", "sd")]
        x, y = (e.coordinates(torch.from_numpy(z[ix]), mean, sd) for z in (a, b))
        for k, fn in nets.items():
            v = score_pair(fn(x), fn(y), d, len(test["stage"]))
            records[k].append(v)
    values = {k: np.mean(v, axis=0) for k, v in records.items()}
    rows = []
    for (arm, s), value in values.items():
        rows.append(
            dict(
                **stats,
                arm=arm,
                seed=s,
                **dict(
                    zip(("accuracy", "gap", "own", "other"), value.mean(0), strict=True)
                ),
            )
        )
    by_arm = {
        arm: np.mean([v for (name, _), v in values.items() if arm == name], axis=0)
        for arm in ROLES
    }
    return rows, by_arm, test


def summary(values, stage):
    check(set(np.unique(stage)) == set(range(4)), "Missing stage")
    rng = np.random.default_rng(SEED)
    draws = np.column_stack(
        [
            rng.choice(
                np.flatnonzero(stage == s), size=(N_BOOT, int((stage == s).sum()))
            )
            for s in range(4)
        ]
    )
    comparisons = {}
    for k in ROLES[:-1]:
        d = values["jepa"] - values[k]
        gain = 100 * d[:, 0].mean()
        lo, hi = np.quantile(100 * d[:, 0][draws].mean(1), [0.025, 0.975])
        comparisons[k] = {
            "gain_pp": float(gain),
            "lo": float(lo),
            "hi": float(hi),
            "improved_people": int((d[:, 0] > 0).sum()),
            "mean_gap_difference": float(d[:, 1].mean()),
        }
    return {
        "donors": len(stage),
        "not_ad_low_intermediate_high": np.bincount(stage).tolist(),
        "summary": {
            k: {"accuracy": float(x[:, 0].mean()), "mean_gap": float(x[:, 1].mean())}
            for k, x in values.items()
        },
        "paired_minus_reference": comparisons,
        "passes_pairing_check": all(
            comparisons[k]["gain_pp"] >= 1 and comparisons[k]["lo"] > 0
            for k in ("shuffled", "recon")
        ),
    }


def run(inputs, enc, control, out, unwhitened=False):
    torch.set_num_threads(1)
    rows = []
    measurements = {k: [] for k in ROLES}
    people = []
    labels = []
    for fold in GROUPS["cv"]:
        part, values, test = score_fold(inputs, enc, control, fold, unwhitened)
        people.extend(test["ids"])
        labels.extend(test["stage"])
        rows.extend(part)
        for k in ROLES:
            measurements[k].append(values[k])
        print("Processed fold", fold, flush=True)
    check(len(set(people)) == len(people) == 37, "Out-of-fold coverage")
    table = summary(
        {k: np.concatenate(v) for k, v in measurements.items()}, np.asarray(labels)
    )
    name = "unwhitened" if unwhitened else "pairing"
    if unwhitened:
        table.pop("passes_pairing_check")
        table["exploratory"] = True
    text = json.dumps(table, indent=2, allow_nan=False)
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / (name + ".csv"), rows)
    (out / (name + ".json")).write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("inputs", "enc", "control", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--unwhitened", action="store_true")
    run(**vars(p.parse_args()))
