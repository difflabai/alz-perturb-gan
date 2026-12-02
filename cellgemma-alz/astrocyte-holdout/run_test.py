"""Run the frozen whole-knockout experiment from the complete NeuroKO astrocyte release."""

import argparse
import csv
import hashlib
import json
import platform
import time
from datetime import UTC, datetime
from itertools import pairwise
from pathlib import Path

import h5py
import numpy as np
import scipy
from scipy import sparse
from scipy.stats import rankdata, spearmanr

ROOT = Path(__file__).resolve().parent
SIGNATURE = ROOT.parent / "run" / "p2_seaad_signatures.npz"
SIGNATURE_SHA = "22b4a6f1d634b249d97677c024b250b75f0bc5392550a062442b9641fde6c448"
RELEASE_MD5 = "10abe464ca16bcaab07d644adcaae3ff"
CONTROL_LABELS = {"INT", "NT", "Non-Targeting"}
ENDPOINTS = ("cosine", "projection")


def file_hash(path, algorithm="sha256"):
    with path.open("rb") as f:
        return hashlib.file_digest(f, algorithm).hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def write_csv(path, rows):
    with path.open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def strings(obj):
    if isinstance(obj, h5py.Dataset):
        return obj.asstr()[:]
    if "codes" in obj:
        codes = obj["codes"][:]
        if np.any(codes < 0):
            raise ValueError(f"Missing labels in {obj.name}")
        return strings(obj["categories"])[codes]
    if obj["mask"][:].any():
        raise ValueError(f"Missing strings in {obj.name}")
    return strings(obj["values"])


def hashed_order(names, prefix):
    return sorted(names, key=lambda k: hashlib.sha256((prefix + k).encode()).digest())


def panel(targets, batches, genes):
    coverage = {}
    for name in sorted(set(targets) - CONTROL_LABELS):
        coverage[name] = [
            int(np.sum((targets == name) & (batches == b))) for b in (0, 1)
        ]
    eligible = [
        name
        for name, n in coverage.items()
        if name in genes and min(n) >= 100 and sum(n) >= 300
    ]
    names = hashed_order(eligible, "astro-holdout-v1|")
    n_test = len(names) // 3
    return coverage, names[n_test:], names[:n_test]


def split_controls(targets, batches, ids):
    readout = np.zeros(len(ids), dtype=bool)
    feature = np.zeros(len(ids), dtype=bool)
    for b in (0, 1):
        rows = np.flatnonzero((targets == "INT") & (batches == b))
        ordered = sorted(
            rows,
            key=lambda i: hashlib.sha256(
                ("astro-control-v1|" + ids[i]).encode()
            ).digest(),
        )
        readout[ordered[::2]] = True
        feature[ordered[1::2]] = True
    return readout, feature


class Counts:
    """Yield counts only for authorized rows, including their full library denominator."""

    def __init__(self, group):
        if group.attrs["encoding-type"] != "csr_matrix":
            raise ValueError("Expected a CSR count matrix")
        self.ptr = group["indptr"][:]
        self.data = group["data"]
        self.cols = group["indices"]
        self.shape = tuple(group.attrs["shape"])

    def selected(self, rows, columns):
        if len(rows) > 1 and np.any(np.diff(rows) <= 0):
            raise ValueError("Selected row indices must be sorted and unique")
        for start in range(0, len(rows), 512):
            take = rows[start : start + 512]
            lengths = self.ptr[take + 1] - self.ptr[take]
            ptr = np.r_[0, np.cumsum(lengths, dtype=np.int64)]
            values = np.empty(ptr[-1], dtype=self.data.dtype)
            indices = np.empty(ptr[-1], dtype=self.cols.dtype)
            boundaries = np.r_[0, np.flatnonzero(np.diff(take) != 1) + 1, len(take)]
            for left, right in pairwise(boundaries):
                span = slice(self.ptr[take[left]], self.ptr[take[right - 1] + 1])
                dest = slice(ptr[left], ptr[right])
                values[dest] = self.data[span]
                indices[dest] = self.cols[span]
            mat = sparse.csr_matrix(
                (values, indices, ptr), shape=(len(take), self.shape[1])
            )
            totals = np.asarray(mat.sum(axis=1, dtype=np.float64)).ravel()
            if np.any(totals <= 0):
                raise ValueError("Empty library")
            yield take, totals, mat[:, columns]


def endpoints(counts, targets, batches, readout, names, columns, reverse_signature):
    labels = names + ["INT"]
    lookup = {name: i for i, name in enumerate(labels)}
    rows = np.flatnonzero(np.isin(targets, names) | readout)
    shape = (2 * len(labels), len(columns))
    sums = np.zeros(shape)
    library = np.zeros(shape[0])
    for batch_rows, totals, matrix in counts.selected(rows, columns):
        groups = (
            np.array([lookup[x] for x in targets[batch_rows]])
            + len(labels) * batches[batch_rows]
        )
        np.add.at(library, groups, totals)
        member = sparse.csr_matrix(
            (np.ones(len(groups)), (groups, np.arange(len(groups)))),
            shape=(shape[0], len(groups)),
        )
        sums += (member @ matrix).toarray()
    if np.any(library == 0):
        raise ValueError("A required pseudobulk is empty")
    bulk = np.log1p(sums / library[:, None] * 1e4).reshape(2, len(labels), -1)
    shifts = bulk[:, :-1] - bulk[:, -1:]
    projected = shifts @ (reverse_signature / np.linalg.norm(reverse_signature))
    with np.errstate(invalid="ignore", divide="ignore"):
        cosine = projected / np.linalg.norm(shifts, axis=2)
    return np.stack([cosine, projected], axis=-1)  # batch, target, endpoint


def rho(a, b):
    if np.ptp(a) == 0 or np.ptp(b) == 0:
        return None
    return float(spearmanr(a, b).statistic)


def agreement(a, b, infer=True):
    point = rho(a, b)
    result = {"rho": point}
    if not infer or point is None:
        return result
    ar = rankdata(a)
    br = rankdata(b)
    ar -= ar.mean()
    br -= br.mean()
    observed = ar @ br
    perm = np.random.default_rng(20261202)
    exceed = sum(ar @ perm.permutation(br) >= observed for _ in range(9999))
    result["p_one_sided"] = (1 + int(exceed)) / 10000
    boot = np.random.default_rng(20261203)
    intervals = []
    for _ in range(20):
        ix = boot.integers(0, len(a), (250, len(a)))
        ra, rb = rankdata(a[ix], axis=1), rankdata(b[ix], axis=1)
        ra -= ra.mean(axis=1, keepdims=True)
        rb -= rb.mean(axis=1, keepdims=True)
        denom = np.linalg.norm(ra, axis=1) * np.linalg.norm(rb, axis=1)
        valid = denom > 0
        intervals.extend(np.sum(ra[valid] * rb[valid], axis=1) / denom[valid])
    result["target_bootstrap_95"] = np.quantile(intervals, [0.025, 0.975]).tolist()
    return result


def control_features(counts, batches, feature_rows, target_cols, feature_cols):
    columns = np.r_[target_cols, feature_cols]
    data = [[], []]
    for ix, totals, mat in counts.selected(np.flatnonzero(feature_rows), columns):
        norm = np.log1p(mat.toarray() / totals[:, None] * 1e4)
        for b in (0, 1):
            data[b].append(norm[batches[ix] == b])
    features = []
    for parts in data:
        values = np.concatenate(parts)
        mean = values.mean(0)
        centered = values - mean
        length = np.linalg.norm(centered, axis=0)
        centered /= np.where(length == 0, 1, length)
        n = len(target_cols)
        features.append(
            np.column_stack([mean[:n], centered[:, :n].T @ centered[:, n:]])
        )
    return np.mean(features, axis=0)


def predict(x_train, y_train, x_test, train_names):
    import torch
    from torch import nn

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    mean, scale = x_train.mean(0), x_train.std(0)
    x, xt = [(a - mean) / np.where(scale > 0, scale, 1) for a in (x_train, x_test)]
    ym, ys = y_train.mean(0), y_train.std(0)
    y = (y_train - ym) / np.where(ys > 0, ys, 1)
    neighbors = [
        sorted(
            range(len(x)), key=lambda i: (abs(row[0] - x_train[i, 0]), train_names[i])
        )[:5]
        for row in x_test
    ]
    weights = np.linalg.solve(x.T @ x + 10 * np.eye(x.shape[1]), x.T @ y)
    arms = {
        "mean": np.tile(ym, (len(xt), 1)),
        "expression_knn": y_train[neighbors].mean(1),
        "ridge": (xt @ weights) * ys + ym,
    }
    x_tensor, xt_tensor, y_tensor = [
        torch.tensor(a, dtype=torch.float32) for a in (x, xt, y)
    ]
    replicas = []
    for seed in (0, 1, 2):
        torch.manual_seed(seed)
        model = nn.Sequential(nn.Linear(x.shape[1], 16), nn.ReLU(), nn.Linear(16, 2))
        opt = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01)
        for _ in range(200):
            opt.zero_grad()
            nn.functional.mse_loss(model(x_tensor), y_tensor).backward()
            opt.step()
        with torch.no_grad():
            replicas.append(model(xt_tensor).numpy())
    arms["mlp"] = np.mean(replicas, axis=0) * ys + ym
    return arms


def run(data, out):
    if out.exists():
        raise FileExistsError(f"Choose a new output directory: {out}")
    started = datetime.now(UTC).isoformat()
    start = time.monotonic()
    if file_hash(data, "md5") != RELEASE_MD5 or file_hash(SIGNATURE) != SIGNATURE_SHA:
        raise ValueError("Release or signature checksum mismatch")
    with h5py.File(data, "r", rdcc_nbytes=48 << 20) as f:
        genes = strings(f["var"][f["var"].attrs["_index"]])
        targets = strings(f["obs/target_gene"])
        ids = strings(f["obs"][f["obs"].attrs["_index"]])
        batch_names, batches = np.unique(
            strings(f["obs/sequencing_batch"]), return_inverse=True
        )
        if (
            len(batch_names) != 2
            or len(set(genes)) != len(genes)
            or len(set(ids)) != len(ids)
        ):
            raise ValueError("Expected two batches and unique genes and cells")
        gmap = {g: i for i, g in enumerate(genes)}
        with np.load(SIGNATURE, allow_pickle=True) as sig:
            pairs = [
                (gmap[g], v)
                for g, v in zip(sig["genes"], sig["sig_seaad_Astrocyte"])
                if g in gmap
            ]
        columns = np.array([c for c, _ in pairs])
        disease = np.array([v for _, v in pairs])
        order = np.argsort(-np.abs(disease))
        support = order[:2000]
        if len(support) != 2000 or np.linalg.norm(disease[support]) == 0:
            raise ValueError("Incomplete signature")
        coverage, dev, test = panel(targets, batches, gmap)
        readout, features = split_controls(targets, batches, ids)
        out.mkdir(parents=True)
        write_json(
            out / "split.json",
            {
                "development": dev,
                "test": test,
                "coverage": coverage,
                "batch_order": batch_names.tolist(),
            },
        )
        counts = Counts(f["X"])
        result = {
            "started_utc": started,
            "release_md5": RELEASE_MD5,
            "signature_sha256": SIGNATURE_SHA,
            "protocol_sha256": file_hash(ROOT / "PROTOCOL.md"),
            "code_sha256": file_hash(Path(__file__)),
            "environment": {
                "python": platform.python_version(),
                "numpy": np.__version__,
                "scipy": scipy.__version__,
                "h5py": h5py.__version__,
            },
            "split_sha256": file_hash(out / "split.json"),
            "development_targets": len(dev),
            "test_targets": len(test),
            "release_cells": len(ids),
            "release_genes": len(genes),
            "batches": batch_names.tolist(),
            "control_readout_cells": np.bincount(batches[readout]).tolist(),
            "control_feature_cells": np.bincount(batches[features]).tolist(),
            "neural_network_fits": 0,
            "ridge_fits": 0,
            "gpu_hours": 0.0,
            "test_outcomes_opened": False,
        }

        def finish(status):
            result["outcome"] = status
            result["finished_utc"] = datetime.now(UTC).isoformat()
            result["elapsed_seconds"] = round(time.monotonic() - start, 2)
            write_json(out / "result.json", result)
            print(json.dumps(result, indent=2), flush=True)

        if len(dev) < 30 or len(test) < 20:
            return finish("stop_insufficient_coverage")
        print(f"Evaluating repeatability on {len(dev)} development targets", flush=True)

        def measure(names):
            return endpoints(
                counts,
                targets,
                batches,
                readout,
                names,
                columns[support],
                -disease[support],
            )

        training = measure(dev)
        if not np.isfinite(training).all():
            return finish("stop_undefined_development_endpoint")
        write_csv(
            out / "development_scores.csv",
            [
                {
                    "target": target,
                    "batch": batch,
                    "cosine": training[b, i, 0],
                    "projection": training[b, i, 1],
                }
                for b, batch in enumerate(batch_names)
                for i, target in enumerate(dev)
            ],
        )
        result["repeatability"] = {
            name: agreement(*training[:, :, j]) for j, name in enumerate(ENDPOINTS)
        }
        gate = result["repeatability"]["cosine"]
        if gate["rho"] is None or gate["rho"] < 0.30 or gate["p_one_sided"] > 0.05:
            return finish("stop_repeatability")
        print(
            "Repeatability passed. Fitting frozen models on development targets.",
            flush=True,
        )
        names = dev + test
        mask = ~np.isin(genes[columns[order]], list(set(targets)))
        ref_cols = columns[order[mask]][:256]
        if len(ref_cols) != 256:
            raise ValueError("Incomplete control feature panel")
        x = control_features(
            counts, batches, features, [gmap[g] for g in names], ref_cols
        )
        arms = predict(x[: len(dev)], training.mean(0), x[len(dev) :], dev)
        import torch

        result["environment"]["torch"] = str(torch.__version__)
        result["neural_network_fits"] = 3
        result["ridge_fits"] = 1
        path = out / "frozen_predictions.csv"
        write_csv(
            path,
            [
                {
                    "target": t,
                    "arm": arm,
                    "cosine": pred[i, 0],
                    "projection": pred[i, 1],
                }
                for i, t in enumerate(test)
                for arm, pred in arms.items()
            ],
        )
        result["predictions_sha256"] = file_hash(path)
        print(f"Predictions frozen: {result['predictions_sha256']}", flush=True)
        result["test_outcomes_opened"] = True
        truth = measure(test)
        if not np.isfinite(truth).all():
            return finish("stop_undefined_test_endpoint")
        write_csv(
            out / "test_scores.csv",
            [
                {
                    "target": t,
                    "batch": bname,
                    "cosine": truth[b, i, 0],
                    "projection": truth[b, i, 1],
                }
                for b, bname in enumerate(batch_names)
                for i, t in enumerate(test)
            ],
        )
        result["heldout"] = {}
        for arm, pred in arms.items():
            results = {}
            for j, name in enumerate(ENDPOINTS):
                stats = agreement(pred[:, j], truth.mean(0)[:, j], infer=arm == "mlp")
                stats["batch_rhos"] = [rho(pred[:, j], val[:, j]) for val in truth]
                results[name] = stats
            result["heldout"][arm] = results
        model = result["heldout"]["mlp"]["cosine"]
        best = max(
            result["heldout"][arm]["cosine"]["rho"] or 0 for arm in arms if arm != "mlp"
        )
        result["best_baseline_rho"] = best
        passed = (
            model["rho"] is not None
            and model["rho"] >= 0.20
            and model["rho"] - best >= 0.05
            and model["p_one_sided"] <= 0.05
        )
        return finish("unseen_ranking_passed" if passed else "unseen_ranking_failed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    run(args.data, args.out)
