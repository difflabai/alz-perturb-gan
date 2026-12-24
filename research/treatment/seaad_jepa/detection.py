"""Challenge sparse-count detection in measured and generated populations."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from external import contrast, read_psychad
from marker_checks import product
from metrics import MEASURED, donor_profiles, empirical, group_average
from prepare import STAGES, array_file, check
from score import GROUPS, MANIFEST, SEEDS, STEPS, read_split, write_csv


def probability(total, count, depth):
    """Probability a uniformly sampled set of molecules contains this gene.

    Avoid computing enormous binomial coefficients. For k marked molecules
    the chance they all fall in the unsampled portion equals (N-d)_k/(N)_k,
    where the subscript denotes the falling factorial.
    """
    check(
        (total >= depth).all()
        and (count >= 0).all()
        and (count <= total).all()
        and (total == total.astype(int)).all()
        and (count == count.astype(int)).all()
        and depth > 0
        and depth == int(depth),
        "Invalid library",
    )
    missed = np.ones(total.shape, dtype=float)
    for i in range(int(count.max())):
        j = count > i
        missed[j] *= np.maximum(0, 1 - depth / (total[j].astype(float) - i))
    return 1 - missed


def depth_check(path, out):
    x, genes, donor, meta, _ = read_psychad(path)
    field = np.flatnonzero(genes == "CLEC5A").item()
    k = x[:, field].toarray().ravel().astype(int)
    total = np.asarray(x.sum(axis=1)).ravel().astype(int)
    case, ctrl = (meta["diagnosis"] == key for key in ("Alzheimer", "control"))
    size = np.bincount(donor)
    table = {}
    for key, values in [
        ("observed", k > 0),
        ("at_least_two", k >= 2),
        ("draw_500", probability(total, k, 500)),
    ]:
        table[key] = np.bincount(donor, values) / size
    rows = contrast(
        table, case, ctrl, "PsychAD", "Alzheimer vs control", fields=tuple(table)
    )
    out.mkdir(exist_ok=True, parents=True)
    write_csv(out / "depth.csv", rows)
    for r in rows:
        print(r["measure"], r["difference"], r["lo"], r["hi"])


def extract(q, ix):
    return np.stack([1 - q["zero"][:, ix], q["profile"][:, ix]], axis=1)


def measure(a, arm, s, study, pred, fold, digest):
    ix = np.flatnonzero(a["genes"] == "CLEC5A").item()
    if arm in MEASURED:
        return extract(empirical(a, pooled=arm == "pooled"), ix)
    step = STEPS[study][-1]
    path = pred / fold / f"{arm}-{s}-{step}.npz"
    q = array_file(path)
    check(
        q["training"] == digest
        and q["arm"] == arm
        and q["seed"] == s
        and q["step"] == step
        and q["fold"] == fold
        and q["cells_per_stage"] == 65536,
        "Misaligned sample",
    )
    return extract(q, ix)


def describe(study, arm, seed, stats, y=None, by=None, stage=None):
    p, x = stats[3]
    q, z = stats[0]
    comp = product(p, q, x, z)
    change = float(x - z)
    row = dict(
        study=study,
        arm=arm,
        seed=seed,
        delta_log=change,
        delta_detection=float(p - q),
        **comp,
    )
    for key, (fraction, avg) in zip(STAGES, stats, strict=True):
        name = key.lower().replace(" ", "_")
        row[name + "_detection"] = float(fraction)
        row[name + "_mean_log"] = float(avg)
        row[name + "_if_positive"] = float(avg / fraction) if fraction > 0 else None
    if y is not None:
        absolute = np.abs(y - by)
        row["held_detection_mae"], row["held_log_mae"] = group_average(
            absolute, stage
        ).mean(0)
    return row


def models(inputs, pred, out):
    rows = []
    for study, folds in GROUPS.items():
        estimates, truth, groups = {}, [], []
        for fold in folds:
            a, b, digest = read_split(inputs, fold)
            ix = np.flatnonzero(a["genes"] == "CLEC5A").item()
            truth.append(extract(donor_profiles(b), ix))
            groups.append(b["stage"])
            for arm in [*MANIFEST[study], *MEASURED]:
                for s in [None] if arm in MEASURED else SEEDS:
                    z = measure(a, arm, s, study, pred, fold, digest)
                    estimates.setdefault((arm, s), []).append(z[b["stage"]])
        actual = np.concatenate(truth)
        stage = np.concatenate(groups)
        # The four-person holdout has one person per stage. Keep its individual
        # measurements private and publish only model comparisons.
        if study == "cv":
            rows.append(describe(study, "held", None, group_average(actual, stage)))
        for (arm, s), pieces in estimates.items():
            y = np.concatenate(pieces)
            stages = group_average(y, stage)
            rows.append(describe(study, arm, s, stages, y, actual, stage))
    write_csv(out / "detection.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    option = parser.add_mutually_exclusive_group(required=True)
    option.add_argument("--psychad", type=Path)
    option.add_argument("--pred", type=Path)
    args = parser.parse_args()
    if args.psychad:
        depth_check(args.psychad, args.out)
    else:
        if not args.inputs:
            parser.error("Comparing models needs --inputs")
        models(args.inputs, args.pred, args.out)
