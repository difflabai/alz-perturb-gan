"""Rebuild the historical SEA-AD count panel and pin three development folds.

No network access. Only the development cohort is read. Patient-level arrays
stay in the caller's private directory. The historical feature list predates
this study and is recovered from the saved training-only donor totals.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from sklearn.utils.extmath import randomized_svd

ROOT = Path(__file__).resolve().parents[3]
ANALYSIS = ROOT / "analysis"
PLAN = ANALYSIS / "primamente_inference_hypothesis_plan_20261108.json"
FOLDS = ANALYSIS / "improve_20261109/folds.json"
ANCHORS = ANALYSIS / "empirical_challenge_20261114/cache_and_fit_anchors.json"
HISTORICAL = "original"
STAGES = ("Not AD", "Low", "Intermediate", "High")
WIDE = [
    "793ef9caaaa220aeea01dabd83f96cef1a93b2bad770d6f41df00dfeedb526f6",
    "04447566ab9b19258bcf735b62acd870498396b41898fd72be5c9d5dfd4f2d40",
    "9032ba0d3c40d2f8309020a7f98930bc2af0b7df95d18b762b92678d418c1f17",
]
TOTALS = "957e720001f29f4ff6ed424c91114f48ae9639a91985b3eb4cb757865034248a"
CAL_METADATA = "9c986e94b532f62114411a53500dcb0c4cb3d6c4971575d4c42b4fdbfbbfbe0b"
CAL_COUNTS = "b33ba3bd636313a388d34b3592b6971e9f9610e8e136b5be901abf5000c59b72"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def check(predicate, message):
    if not predicate:
        raise ValueError(message)


def checked(path, digest):
    check(sha(path) == digest, f"Source differs from archive: {path.name}")
    return path


def split_plan(fold):
    splits = json.loads(FOLDS.read_text())
    known = set(splits["development_donors"])
    if fold == HISTORICAL:
        training = json.loads(PLAN.read_text())["optimization_donors"]
        held = sorted(known - set(training))
    else:
        s = splits["inner_folds"][int(fold)]
        training, held = s["train_donors"], s["heldout_donors"]
    check(
        len(known) == 37
        and len(training) + len(held) == 37
        and set(training + held) == known
        and not known.intersection(splits["sealed_evaluation_donors_fold0"]),
        "Unexpected donor split",
    )
    return training, held, splits["stage_by_donor"]


def input_dir(cache, panel, fold):
    folder = cache / panel / f"fold{fold}"
    digest = (
        WIDE[int(fold)]
        if panel == "wide"
        else json.loads(ANCHORS.read_text())["caches"][str(fold)]["manifest_sha256"]
    )
    meta = json.loads(checked(folder / "manifest.json", digest).read_text())
    return folder, meta["files_SHA256"]


def array_file(path):
    with np.load(path, allow_pickle=False) as f:
        return dict(f)


def part(cache, panel, fold, which):
    folder, hashes = input_dir(cache, panel, fold)

    def source(name):
        key = f"{which}/{name}.npz"
        return checked(folder / key, hashes[key])

    meta = array_file(source("metadata"))
    x = sp.load_npz(source("counts")).tocsr()
    check(x.shape == (len(meta["cell"]), len(meta["genes"])), "Wrong panel size")
    return meta, x


def log_counts(counts):
    x = counts.astype(np.float32)
    return np.log1p(x * (1e4 / np.maximum(x.sum(1, keepdims=True), 1)))


def training_space(x):
    # Same algorithm and order of floating point operations as the old fit.
    y = log_counts(x)
    mean, sd = y.mean(0), y.std(0) + 1e-6
    z = (y - mean) / sd
    rows = np.random.default_rng(0).choice(len(z), min(20000, len(z)), replace=False)
    _, _, vt = randomized_svd(z[rows], n_components=50, n_iter=5, random_state=0)
    w = vt.T.copy()
    scale = np.maximum((z @ w).std(0), 1e-6)
    return {"mean": mean, "sd": sd, "W": w, "pc_sd": scale}


def pack(x, cells, donors, types, genes, cohort, stages):
    check(
        x.shape == (len(cells), 2000) and len(set(cells)) == len(cells), "Cell mismatch"
    )
    check(len(set(genes)) == 2000 and "CLEC5A" in genes, "Unexpected panel")
    check(
        set(cohort) == set(donors) and len(types) == len(donors) == len(cells),
        "Donor mismatch",
    )
    check(
        np.isfinite(x).all()
        and x.min() >= 0
        and (x == x.astype(np.int32)).all()
        and x.sum(1).min() > 0,
        "Invalid raw counts",
    )
    donor = np.array([cohort.index(d) for d in donors])
    stage = np.array([stages[d] for d in cohort])
    check(
        set(stage) == set(range(4)) and set(types) <= set(range(6)),
        "Invalid annotations",
    )
    return {
        "counts": x.astype(np.float32),
        "donor": donor,
        "stage": stage,
        "subtype": np.asarray(types),
        "genes": genes,
        "ids": np.array(cohort),
        "row_id": np.asarray(cells),
    }


def reconstruct(cache, totals_path):
    """Recover just the earlier 33 training donors, never fit across folds."""
    cohort, _, stages = split_plan(HISTORICAL)
    totals = array_file(checked(totals_path, TOTALS))
    genes = totals["genes"]
    check(list(totals["donors"]) == cohort, "Wrong historical cohort")
    # The split archives are storage shards. No learned weights, statistics
    # or HVG selection from a shard enters the reconstructed training data.
    needed = set(genes)
    cell_order = None
    cols, hvg = {}, {}
    for panel, n in (("wide", 3), ("hvg2000", 9)):
        for fold in range(n):
            if not needed:
                break
            pieces = [part(cache, panel, fold, name) for name in ("train", "heldout")]
            xy = [m["genes"] for m, _ in pieces]
            check(np.array_equal(*xy), "Inconsistent gene axis")
            used = [i for i, gene in enumerate(xy[0]) if gene in needed]
            if not used:
                continue

            def joined(k, pieces=pieces):
                return np.concatenate([m[k] for m, _ in pieces])

            donor, cell, typ = map(joined, ("donor", "cell", "type"))
            keep = np.concatenate([np.flatnonzero(donor == d) for d in cohort])
            if cell_order is None:
                cell_order = cell[keep]
                donor_order = donor[keep]
                type_order = typ[keep]
            row = {cell[i]: i for i in keep}
            check(
                len(row) == len(keep) == len(cell_order)
                and set(cell_order) == set(row),
                "Missing or duplicated cell identity",
            )
            idx = np.array([row[c] for c in cell_order])
            check(
                np.array_equal(donor[idx], donor_order)
                and np.array_equal(typ[idx], type_order),
                "Cell labels changed between caches",
            )
            counts = sp.vstack([x[:, used] for _, x in pieces], format="csr")[
                idx
            ].toarray()
            for gene, values in zip(xy[0][used], counts.T):
                cols[gene] = values
                hvg[gene] = pieces[0][0]["hvg"][xy[0].tolist().index(gene)]
                needed.remove(gene)
    check(not needed, f"Missing {len(needed)} historical genes")
    result = pack(
        np.stack([cols[g] for g in genes], 1),
        cell_order,
        donor_order,
        type_order,
        genes,
        cohort,
        stages,
    )
    check(
        len(result["counts"]) == 14762
        and np.array_equal(result["stage"], totals["stages"]),
        "Wrong historical dimensions or stages",
    )
    y = log_counts(result["counts"]).astype(np.float64)
    sums = np.zeros_like(totals["sums"])
    sizes = np.zeros_like(totals["n"])
    for d in range(len(cohort)):
        for t in range(7):
            m = result["donor"] == d
            if t:
                m &= result["subtype"] == t - 1
            sums[d, t] = y[m].sum(0)
            sizes[d, t] = m.sum()
    err = np.max(np.abs(sums - totals["sums"]))
    print(
        "Historical training cell counts match:",
        np.array_equal(sizes, totals["n"]),
        "max log sum discrepancy:",
        err,
        flush=True,
    )
    check(
        np.array_equal(sizes, totals["n"]) and err < 0.001,
        "Cannot reproduce the saved expression totals",
    )
    # Recreate the original sparse file, including column order within rows.
    order = np.argsort([hvg[g] for g in genes])
    matrix = sp.csr_matrix(result["counts"][:, order].astype(np.int32))[
        :, np.argsort(order)
    ]
    buf = io.BytesIO()
    sp.save_npz(buf, matrix)
    found = hashlib.sha256(buf.getvalue()).hexdigest()
    required = next(
        v
        for k, v in json.loads(PLAN.read_text())["input_SHA256"].items()
        if k.endswith("/counts_hvg.npz")
    )
    check(found == required, "Historical count matrix hash mismatch")
    print("Verified original raw matrix SHA-256", found, flush=True)
    return result, float(err), found


def save(path, arrays):
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    with path.with_suffix(".partial").open("wb") as f:
        np.savez_compressed(f, **arrays)
    path.with_suffix(".partial").replace(path)
    return sha(path)


def prepare(cache, totals, calibration, out, folds):
    for fold in folds:
        train, held, stages = split_plan(fold)
        receipt = {"fold": fold}
        if fold == HISTORICAL:
            a, err, receipt["original_counts_sha256"] = reconstruct(cache, totals)
            receipt["max_log_sum_error"] = err
            m = array_file(checked(calibration / "metadata.npz", CAL_METADATA))
            x = sp.load_npz(checked(calibration / "counts_hvg.npz", CAL_COUNTS))
            b = pack(
                x.toarray(), m["cell"], m["donor"], m["type"], a["genes"], held, stages
            )
            check(
                len(b["counts"]) == 2270 and np.array_equal(b["stage"], m["stage"]),
                "Calibration alignment error",
            )
            a.update(training_space(a["counts"]))
        else:
            parts = []
            for which, ids in (("train", train), ("heldout", held)):
                m, x = part(cache, "hvg2000", fold, which)
                parts.append(
                    pack(
                        x.toarray(),
                        m["cell"],
                        m["donor"],
                        m["type"],
                        m["genes"],
                        ids,
                        stages,
                    )
                )
            a, b = parts
            parent, hashes = input_dir(cache, "hvg2000", fold)
            space = array_file(checked(parent / "space.npz", hashes["space.npz"]))
            check(np.array_equal(space["genes"], a["genes"]), "PCA gene order")
            a.update({k: space[k] for k in ("mean", "sd", "W", "pc_sd")})
        check(
            not set(a["row_id"]).intersection(b["row_id"])
            and not set(a["ids"]).intersection(b["ids"])
            and np.array_equal(a["genes"], b["genes"]),
            "Cross-split leakage or panel mismatch",
        )
        for role, data in (("train", a), ("hold", b)):
            receipt[role] = {
                "donors": np.bincount(data["stage"]).tolist(),
                "cells": len(data["counts"]),
                "sha256": save(out / fold / f"{role}.npz", data),
            }
        (out / fold / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
        print(receipt, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("cache", "totals", "calibration", "out"):
        p.add_argument("--" + arg, required=True, type=Path)
    p.add_argument(
        "--folds",
        nargs="+",
        default=["original", "0", "1", "2"],
        choices=["original", "0", "1", "2"],
    )
    prepare(**vars(p.parse_args()))
