"""Marker replication and specificity on development donors and PsychAD MSSM."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import h5py
import numpy as np
import scipy.sparse as sp
from scipy.optimize import linear_sum_assignment
from scipy.stats import spearmanr

from metrics import N_BOOT, SEED, empirical
from prepare import STAGES, array_file, check, save
from psychad_source import CONTENT_SHA, PSYCHAD_SHA, verify
from score import read_split, write_csv

DATASET = "37a17b78-4864-4a42-b67b-31c00962795a"


def column(group, name):
    x = group[name]
    if isinstance(x, h5py.Group):
        i = x["codes"][:]
        check(i.min() >= 0, "Missing category")
        return x["categories"].asstr()[:][i]
    return x.asstr()[:] if x.dtype.kind in "OS" else x[:]


def read_psychad(path):
    with h5py.File(verify(path), "r") as f:
        ob = f["obs"]
        check(
            set(column(ob, "tissue")) == {"dorsolateral prefrontal cortex"}
            and set(column(ob, "dataset_id")) == {DATASET},
            "Wrong source",
        )
        info = {
            k: column(ob, k)
            for k in ("diagnosis", "donor_id", "sex", "disease", "is_primary_data")
        }
        mapping = {
            "normal": "control",
            "dementia || Alzheimer disease": "Alzheimer",
            "Lewy body dementia": "Lewy",
            "dementia || Lewy body dementia": "Lewy",
        }
        check(
            set(info["disease"]) == set(mapping)
            and all(
                mapping[x] == y for x, y in zip(info["disease"], info["diagnosis"])
            ),
            "Unexpected diagnosis mapping",
        )
        x = f["X"]
        check(x.attrs["encoding-type"] == "csr_matrix", "Expected sparse raw counts")
        counts = sp.csr_matrix(
            tuple(x[k][:] for k in ("data", "indices", "indptr")),
            shape=tuple(x.attrs["shape"]),
        )
        check(
            counts.shape == (64816, 34176)
            and np.isfinite(counts.data).all()
            and counts.data.min() >= 0
            and np.array_equal(counts.data, counts.data.astype(np.int32)),
            "Invalid counts",
        )
        genes = column(f["var"], "feature_name")
        pos = np.flatnonzero(genes == "CLEC5A")
        check(len(pos) == 1, "Ambiguous CLEC5A")
        gene_id = column(f["var"], "feature_id")[pos[0]]
        meta = {
            "feature": gene_id,
            "primary_rows": int(info["is_primary_data"].sum()),
            "original_cells": len(info["donor_id"]),
        }
    keep = np.asarray(counts.sum(axis=1)).ravel() > 0
    check(
        set(info["donor_id"][keep]) == set(info["donor_id"]),
        "Donor lost after excluding empty rows",
    )
    ids, inverse = np.unique(info["donor_id"][keep], return_inverse=True)
    check(len(ids) == 619, "Unexpected donor count")
    donor_meta = {}
    for key in ("sex", "diagnosis"):
        by = [np.unique(info[key][keep][inverse == i]) for i in range(len(ids))]
        check(all(len(v) == 1 for v in by), "Inconsistent donor labels")
        donor_meta[key] = np.array([v.item() for v in by])
    check(
        [
            int((donor_meta["diagnosis"] == k).sum())
            for k in ("Alzheimer", "control", "Lewy")
        ]
        == [325, 260, 34],
        "Diagnosis counts",
    )
    return counts[keep], genes, inverse, donor_meta, meta


def donor_table(donor, gene_counts, totals):
    check(np.all(totals > 0), "Empty cells")
    size = np.bincount(donor)
    check((size > 0).all(), "Empty donor")

    def sums(a):
        return np.bincount(donor, weights=a)

    return {
        "log": sums(np.log1p(gene_counts * 1e4 / totals)) / size,
        "detected": sums(gene_counts > 0) / size,
        "bulk": sums(gene_counts) * 1e4 / sums(totals),
        "n": size,
        "depth": sums(totals) / size,
    }


def boot(a, b, paired=False):
    check(
        len(a) > 0 and len(b) > 0 and (not paired or len(a) == len(b)),
        "Missing observations",
    )
    rng = np.random.default_rng(SEED)
    diffs = []
    for i in range(0, N_BOOT, 500):
        n = min(500, N_BOOT - i)
        x = rng.integers(len(a), size=(n, len(a)))
        y = x if paired else rng.integers(len(b), size=(n, len(b)))
        diffs.extend(a[x].mean(1) - b[y].mean(1))
    lo, hi = np.quantile(diffs, [0.025, 0.975])
    return float(lo), float(hi)


def contrast(
    table, i, j, cohort, label, *, paired=False, fields=("log", "bulk", "detected")
):
    out = []
    for field in fields:
        a, b = table[field][i], table[field][j]
        lo, hi = boot(a, b, paired)
        d = float(a.mean() - b.mean())
        out.append(
            {
                "cohort": cohort,
                "comparison": label,
                "measure": field,
                "n_a": len(a),
                "n_b": len(b),
                "a": float(a.mean()),
                "b": float(b.mean()),
                "difference": d,
                "lo": lo,
                "hi": hi,
                "leave_one_min": None
                if paired
                else float(
                    min(
                        (a.sum() - a.max()) / (len(a) - 1) - b.mean(),
                        a.mean() - (b.sum() - b.min()) / (len(b) - 1),
                    )
                ),
                "leave_one_max": None
                if paired
                else float(
                    max(
                        (a.sum() - a.min()) / (len(a) - 1) - b.mean(),
                        a.mean() - (b.sum() - b.max()) / (len(b) - 1),
                    )
                ),
                "positive_pairs": int((a > b).sum())
                if paired
                else int((a[:, None] > b[None, :]).sum()),
                "total_pairs": len(a) if paired else len(a) * len(b),
            }
        )
    return out


def match_depth(group, sex, depth):
    a, b = [], []
    for label in np.unique(sex):
        i = np.flatnonzero((group == "Alzheimer") & (sex == label))
        j = np.flatnonzero((group == "control") & (sex == label))
        distance = np.abs(np.log(depth[i, None]) - np.log(depth[None, j]))
        r, c = linear_sum_assignment(distance)
        good = distance[r, c] <= np.log(1.1)
        a.extend(i[r[good]])
        b.extend(j[c[good]])
    a, b = np.array(a), np.array(b)
    check(
        len(set(a)) == len(set(b)) == len(a) == len(b)
        and (sex[a] == sex[b]).all()
        and np.abs(np.log(depth[a] / depth[b])).max() <= np.log(1.1) + 1e-10,
        "Bad matching",
    )
    return a, b


def seaad(a, b):
    counts = np.vstack([a["counts"], b["counts"]])
    gene = int(np.flatnonzero(a["genes"] == "CLEC5A").item())
    stage = np.r_[a["stage"], b["stage"]]
    donor = np.r_[a["donor"], b["donor"] + len(a["stage"])]
    table = donor_table(
        donor, counts[:, gene].astype(float), counts.sum(1, dtype=float)
    )
    calls = contrast(table, stage == 3, stage == 0, "SEA-AD", "High vs Not AD")
    info = []
    for s, name in enumerate(STAGES):
        mask = stage == s
        info.append(
            {
                "group": name,
                "donors": int(mask.sum()),
                "cells": int(table["n"][mask].sum()),
                "log_mean": float(table["log"][mask].mean()),
                "bulk": float(table["bulk"][mask].mean()),
                "detected": float(table["detected"][mask].mean()),
            }
        )
    return calls, info


def project(counts, genes, donor, groups, train, out):
    """Raw held-out PsychAD observations. No fitted models or outcome-dependent gene filter."""
    unique = Counter(genes)
    lookup = {name: i for i, name in enumerate(genes) if unique[name] == 1}
    use = np.array([i for i, g in enumerate(train["genes"]) if g in lookup], dtype=int)
    ids = np.array([lookup[train["genes"][i]] for i in use])
    depth = np.asarray(counts.sum(1)).ravel().astype(np.float64)
    x = counts[:, ids].astype(np.float64).tocsr()
    x.data = np.log1p(x.data * np.repeat(1e4 / depth, np.diff(x.indptr)))
    n = np.bincount(donor)
    weights = sp.csr_matrix(
        (1 / n[donor], (donor, np.arange(len(donor)))), shape=(len(n), len(donor))
    )
    means = (weights @ x).toarray()
    diff = means[groups == "Alzheimer"].mean(0) - means[groups == "control"].mean(0)
    save(out, {"positions": use, "delta": diff, "genes": train["genes"][use]})
    return len(use)


def study(inputs, path, private, out):
    calls, stages = [], []
    if inputs is not None:
        a, b, _ = read_split(inputs, "original")
        calls, stages = seaad(a, b)
    counts, genes, donor, meta, q = read_psychad(path)
    g = meta["diagnosis"]
    i, j, k = [g == v for v in ("Alzheimer", "control", "Lewy")]
    depth = np.asarray(counts.sum(axis=1)).ravel().astype(np.float64)
    pos = int(np.flatnonzero(genes == "CLEC5A").item())
    v = counts[:, pos].toarray().ravel().astype(np.float64)
    table = donor_table(donor, v, depth)
    calls.extend(contrast(table, i, j, "PsychAD", "Alzheimer vs control"))
    for sex in ("female", "male"):
        ix = meta["sex"] == sex
        calls.extend(contrast(table, i & ix, j & ix, "PsychAD", sex, fields=("log",)))
    high_n = table["n"] >= 20
    calls.extend(
        contrast(
            table,
            i & high_n,
            j & high_n,
            "PsychAD",
            "At least 20 nuclei",
            fields=("log",),
        )
    )
    first, second = match_depth(g, meta["sex"], table["depth"])
    calls.extend(
        contrast(table, first, second, "PsychAD", "Matched sex and depth", paired=True)
    )
    calls.extend(contrast(table, i, k, "PsychAD", "Alzheimer vs Lewy", fields=("log",)))
    calls.extend(contrast(table, k, j, "PsychAD", "Lewy vs control", fields=("log",)))
    q.update(
        genes=len(genes),
        cells=len(v),
        archive_sha256=PSYCHAD_SHA,
        decoded_sha256=CONTENT_SHA,
        matched_pairs=len(first),
    )
    if inputs is not None:
        check(
            private is not None, "Specify private location for cross-cohort contrasts"
        )
        q.update(
            shared_unique=project(counts, genes, donor, g, a, private / "psych.npz"),
            names_in_both=len(set(a["genes"]) & set(genes)),
        )
    effects = {
        r["comparison"]: r
        for r in calls
        if r["cohort"] == "PsychAD" and r["measure"] == "log"
    }
    q["retains_marker"] = bool(
        effects["Alzheimer vs control"]["lo"] > 0
        and all(
            effects[x]["difference"] > 0
            for x in ("female", "male", "Matched sex and depth")
        )
    )
    q["separates_lewy"] = bool(effects["Alzheimer vs Lewy"]["lo"] > 0)
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "marker.csv", calls)
    if stages:
        write_csv(out / "seaad_stages.csv", stages)
    (out / "marker.json").write_text(json.dumps(q, indent=2, allow_nan=False) + "\n")
    print(json.dumps(q))


def transfer(inputs, private, pred, out):
    a, _, digest = read_split(inputs, "original")
    q = array_file(private / "psych.npz")
    ix = q["positions"]
    check(np.array_equal(q["genes"], a["genes"][ix]), "Mismatched gene order")
    training = empirical(a)["profile"]
    ref = training[3] - training[0]
    top = np.argsort(-np.abs(ref[ix] / a["sd"][ix]), kind="stable")[:100]
    rows = []
    for arm in ("observed", "archived", "pca", "jepa"):
        if arm == "observed":
            deltas = np.array([ref[ix]])
        else:
            deltas = []
            for seed in range(5):
                r = array_file(pred / "original" / f"{arm}-{seed}-20000.npz")
                check(
                    r["training"] == digest and r["seed"] == seed and r["arm"] == arm,
                    "Unexpected historical prediction",
                )
                deltas.append((r["profile"][3] - r["profile"][0])[ix])
            deltas = np.asarray(deltas)
        for s, delta in enumerate([*deltas, deltas.mean(0)]):
            rows.append(
                {
                    "arm": arm,
                    "seed": "mean" if s == len(deltas) else s,
                    "genes": len(ix),
                    "spearman": float(spearmanr(q["delta"], delta).statistic),
                    "sign_agreement_top100": float(
                        (np.sign(delta[top]) == np.sign(q["delta"][top])).mean()
                    ),
                }
            )
    write_csv(out / "transfer.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("inputs", "private", "out"):
        parser.add_argument("--" + name, type=Path, required=name == "out")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--psychad", type=Path)
    mode.add_argument("--pred", type=Path)
    args = parser.parse_args()
    if args.psychad:
        study(args.inputs, args.psychad, args.private, args.out)
    else:
        if not args.inputs or not args.private:
            parser.error("Transfer needs --inputs and --private")
        transfer(args.inputs, args.private, args.pred, args.out)
