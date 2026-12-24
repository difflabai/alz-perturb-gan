"""Measure storage and precision on real training cells without refitting a GAN.

The reusable writer consumes standardized training rows in fixed-size blocks.
It can take an iterator of dense blocks from disk-backed sparse data. The
small local benchmark supplies the existing historical training split.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch

import encoder
from model import bag_features
from prepare import check, sha

BLOCK = 512
N_BAGS = 256
N_PER_BAG = 128
N_ATLAS = 150_000_000


class Moments:
    """Compute covariance with space bounded by block size and latent width."""

    def __init__(self, width):
        self.n = 0
        self.mean = torch.zeros(width, dtype=torch.float64)
        self.ss = torch.zeros(width, width, dtype=torch.float64)

    @torch.no_grad()
    def add(self, block):
        z = block.detach().cpu().double()
        check(
            z.ndim == 2
            and z.size(1) == len(self.mean)
            and len(z) > 0
            and torch.isfinite(z).all(),
            "Unexpected block",
        )
        mid = z.mean(0)
        a = z - mid
        diff = mid - self.mean
        n = self.n + len(z)
        self.ss += a.T @ a + torch.outer(diff, diff) * (self.n * len(z) / n)
        self.mean += diff * (len(z) / n)
        self.n = n

    def covariance(self):
        check(self.n > 1, "Insufficient data")
        return self.ss / self.n


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


@torch.no_grad()
def cache(blocks, model, rows, width, dest, training, checkpoint):
    """Write a memory-mappable FP16 table. No patient identifiers in the receipt."""
    check(
        not model.training and not any(p.requires_grad for p in model.parameters()),
        "Representation must be frozen",
    )
    dest.mkdir(parents=True, exist_ok=True, mode=0o700)
    temp = dest / "latent.partial"
    path = dest / "latent.npy"
    target = np.lib.format.open_memmap(
        temp, mode="w+", shape=(rows, width), dtype="<f2"
    )
    stats = Moments(width)
    squared = 0.0
    maximum = 0.0
    start = time.perf_counter()
    try:
        for x in blocks:
            start_row = stats.n
            y = model(x).detach().cpu()
            stats.add(y)
            check(stats.n <= rows, "Extra input rows")
            h = y.half()
            check(torch.isfinite(h).all(), "FP16 overflow")
            err = (y - h.float()).double()
            squared += err.square().sum().item()
            maximum = max(maximum, err.abs().max().item())
            target[start_row : stats.n] = h.numpy()
        check(stats.n == rows, "Missing rows")
        target.flush()
        del target
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)
    out = {
        "rows": rows,
        "width": width,
        "precision": "float16",
        "embedding_rmse": (squared / (rows * width)) ** 0.5,
        "embedding_max_abs": maximum,
        "training_max_mean": float(stats.mean.abs().max()),
        "training_covariance_max_error": float(
            (stats.covariance() - torch.eye(width)).abs().max()
        ),
        "seconds_to_write": time.perf_counter() - start,
        "training_sha256": training,
        "encoder_sha256": checkpoint,
        "file_sha256": digest(path),
    }
    partial = dest / "manifest.partial"
    partial.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")
    partial.replace(dest / "manifest.json")
    return out


def open_checked(dest, training, checkpoint):
    manifest = json.loads((dest / "manifest.json").read_text())
    path = dest / "latent.npy"
    check(
        (
            manifest["training_sha256"],
            manifest["encoder_sha256"],
            manifest["file_sha256"],
        )
        == (training, checkpoint, digest(path)),
        "Cache provenance mismatch",
    )
    x = np.load(path, mmap_mode="r", allow_pickle=False)
    check(
        x.dtype == np.dtype("<f2") and x.shape == (manifest["rows"], manifest["width"]),
        "Expected FP16 embeddings",
    )
    return x


@torch.no_grad()
def measure(inputs, enc, private, out):
    torch.set_num_threads(1)
    data, training = encoder.load_training(inputs, "original")
    file = encoder.name(enc, "original", "jepa", 0)
    model = encoder.restore(file, training, "original", "jepa", 0)
    checkpoint = sha(file)
    x, center, sd = (torch.from_numpy(data[k]) for k in ("counts", "mean", "sd"))

    def normalize(block):
        return encoder.coordinates(block, center, sd)

    blocks = (normalize(block) for block in x.split(BLOCK))
    report = cache(blocks, model, len(x), encoder.LATENT, private, training, checkpoint)
    table = open_checked(private, training, checkpoint)
    rng = np.random.default_rng(20261224)
    groups = [np.flatnonzero(data["donor"] == i) for i in range(len(data["stage"]))]
    indices = np.stack(
        [
            rng.choice(groups[d], size=N_PER_BAG, replace=True)
            for d in rng.integers(len(groups), size=N_BAGS)
        ]
    )
    differences = []
    for batches in np.array_split(indices, N_BAGS // 4):
        small = torch.from_numpy(table[batches]).float()
        reference = model(normalize(x[batches].flatten(0, 1))).reshape_as(small)
        differences.append(bag_features(small) - bag_features(reference))
    diff = torch.cat(differences).double()
    report.update(
        {
            "n_bags": N_BAGS,
            "cells_per_bag": N_PER_BAG,
            "block": BLOCK,
            "bag_features": diff.shape[1],
            "bag_rmse": float(diff.square().mean().sqrt()),
            "bag_max_abs": float(diff.abs().max()),
            "input_gene_count": x.shape[1],
            "panel_fraction_nonzero": float(
                np.count_nonzero(data["counts"]) / x.numel()
            ),
            "dense_float32_bytes": x.numel() * 4,
            "cache_payload_bytes": table.nbytes,
            "atlas_cells_assumed": N_ATLAS,
            "atlas_panel_bytes": N_ATLAS * x.shape[1] * 4,
            "atlas_cache_bytes": N_ATLAS * encoder.LATENT * 2,
        }
    )
    check(
        report["training_covariance_max_error"] < 0.001, "Unwhitened training features"
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(out.read_text())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("inputs", "enc", "private", "out"):
        p.add_argument("--" + key, type=Path, required=True)
    measure(**vars(p.parse_args()))
