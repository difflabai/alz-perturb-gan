"""Aggregate released filtered barcodes once per brain without loading Seurat objects."""

import argparse
import csv
import gzip
import hashlib
import io
import tarfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import mmread
from threadpoolctl import threadpool_limits

from source_trial import ARCHIVE, FILES, GROUPS, HERE, match, save, verify

LIPID = ["GPNMB", "LPL", "MYO1E"]
HOME = ["P2RY12", "CX3CR1", "TMEM119"]
MYELOID = ["AIF1", "TYROBP", "CSF1R", "FCER1G"]
PANEL = ["PLA2G7", *LIPID, *HOME, "APOE", "SPP1", "TREM2", "HPRT1", "TBP"]
MARKERS = PANEL + MYELOID
VIEWS = ["all", "filtered", "enriched"]
FIT = "b0acd3ae0e3602dce3625c269a1c5d054891ba98f94910759ca516eea9531288"


def index_archive(t):
    members = t.getmembers()
    if len(members) != len({m.name for m in members}) or not all(
        m.isfile() for m in members
    ):
        raise ValueError("Repeated or non-file members")
    return {m.name: m for m in members}


def tab(t, m):
    with t.extractfile(m) as raw, gzip.open(raw, "rt") as g:
        return list(csv.reader(g, delimiter="\t"))


def read(t, idx, key):
    features = tab(t, idx[key + "_features.tsv.gz"])
    barcodes = tab(t, idx[key + "_barcodes.tsv.gz"])
    if not all(len(v) == 3 and v[2] == "Gene Expression" for v in features):
        raise ValueError("Mixed feature types")
    if len({r[0] for r in barcodes}) != len(barcodes) or any(
        len(r) != 1 for r in barcodes
    ):
        raise ValueError("Barcode ambiguity")
    with (
        t.extractfile(idx[key + "_matrix.mtx.gz"]) as raw,
        gzip.open(raw) as stream,
        threadpool_limits(limits=3),
    ):
        # A local in-memory compressed member avoids sharing tar handles with parser threads.
        counts = mmread(io.BytesIO(stream.read()))
    if (
        counts.shape != (len(features), len(barcodes))
        or counts.dtype.kind not in "iu"
        or counts.data.min() < 0
    ):
        raise ValueError("Expected nonnegative integer counts")
    matrix = counts.tocsr()
    del counts
    return collapse(matrix, [f[1] for f in features])


def masks(total, mit, subset):
    if (
        np.any(total < 0)
        or np.any(mit > total)
        or np.min(mit) < 0
        or np.any(subset < 0)
        or np.any(subset > total)
    ):
        raise ValueError("Invalid library")
    a, b = np.quantile(total, [0.05, 0.95])
    use = (total > 0) & (total >= a) & (total <= b) & (mit <= total * 0.20)
    if not use.any():
        raise ValueError("No valid spots")
    ratio = np.divide(subset, total, out=np.zeros(len(total), float), where=total > 0)
    keep = use & (ratio > 0) & (ratio >= np.quantile(ratio[use], 0.8))
    if not keep.any():
        raise ValueError("No myeloid marker counts")
    return {"all": np.ones(len(total), bool), "filtered": use, "enriched": keep}


def collapse(matrix, symbol):
    idx = pd.Index(symbol, dtype=str)
    if len(symbol) != matrix.shape[0] or any((idx == k).sum() != 1 for k in MARKERS):
        raise ValueError("Marker missing or not unique")
    if not idx.str.startswith("MT-").any():
        raise ValueError("Mitochondrial genes absent")
    total = np.asarray(matrix.sum(0)).ravel()
    mit = np.asarray(matrix[idx.str.startswith("MT-")].sum(0)).ravel()
    chosen = [int(np.flatnonzero(idx == k)[0]) for k in MARKERS]
    focus = matrix[chosen].toarray()
    sub = focus[-len(MYELOID) :].sum(axis=0)
    rows = []
    for name, flag in masks(total, mit, sub).items():
        values = focus[:, flag].sum(1)
        r = {
            "selection": name,
            "spots": int(flag.sum()),
            "library": int(total[flag].sum()),
            "mitochondrial": int(mit[flag].sum()),
        }
        r.update(dict(zip(MARKERS, values, strict=True)))
        rows.append(r)
    return rows


def cache_key():
    return hashlib.sha256(
        (
            FILES[ARCHIVE][1] + hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
        ).encode()
    ).hexdigest()


def extract(root, meta, rebuild=False):
    cache = root / ("private-" + cache_key() + ".csv")
    if not cache.is_file() or rebuild:
        out = []
        with tarfile.open(root / ARCHIVE, "r:") as t:
            idx = index_archive(t)
            if set(meta.index) != {
                k.removesuffix("_matrix.mtx.gz")
                for k in idx
                if k.endswith("_matrix.mtx.gz")
            }:
                raise ValueError("Unexpected specimens")
            for i, label in enumerate(meta.index):
                out.extend(dict(label=label, **r) for r in read(t, idx, label))
                print("Processed", i + 1, "of", len(meta), flush=True)
        frame = pd.DataFrame(out)
        raw = frame.to_csv(index=False, lineterminator="\n").encode()
        if cache.exists() and cache.read_bytes() != raw:
            raise ValueError("Rebuilt data mismatch")
        cache.write_bytes(raw)
    x = pd.read_csv(cache, keep_default_na=False)
    if (
        len(x) != 3 * len(meta)
        or x.duplicated(["label", "selection"]).any()
        or set(x.selection) != set(VIEWS)
        or not set(x.label) == set(meta.index)
    ):
        raise ValueError("Missing or duplicate summaries")
    return x


def selected(agg, meta, key):
    sample = (
        agg.loc[agg.selection == key]
        .set_index("label", verify_integrity=True)
        .loc[meta.index]
    )
    counts = sample[MARKERS].to_numpy(dtype=float)
    if (
        np.min(counts) < 0
        or (sample.spots <= 0).any()
        or (sample.library < counts.sum(1)).any()
        or (sample.library <= 0).any()
    ):
        raise ValueError("Invalid pseudobulk")
    expr = np.log1p(counts * 10000 / sample.library.to_numpy()[:, None])
    return pd.DataFrame(expr, index=meta.index, columns=MARKERS), sample


def summary(agg, meta):
    audit = []
    detection = []
    for selection in VIEWS:
        x, d = selected(agg, meta, selection)
        for group in GROUPS:
            include = meta.group == group
            y = d[include]
            a = {"selection": selection, "group": group, "donors": len(y)}
            r = a.copy()
            for col in ["spots", "library"]:
                for stat in ["min", "median", "max", "sum"]:
                    r[col + "_" + stat] = y[col].agg(stat)
            audit.append(r)
            for marker in MARKERS:
                detection.append(
                    dict(
                        **a,
                        gene=marker,
                        detected=(y[marker] > 0).sum(),
                        median_count=y[marker].median(),
                        mean_log=x.loc[include, marker].mean(),
                    )
                )
    return pd.DataFrame(audit), pd.DataFrame(detection)


def models():
    p = HERE.parent / "forecast.csv"
    if hashlib.sha256(p.read_bytes()).hexdigest() != FIT:
        raise ValueError("Forecast changed")
    x = pd.read_csv(p, float_precision="round_trip")
    if list(x.columns) != ["method", "step", *PANEL] or len(x) != 9:
        raise ValueError("Model mismatch")
    return x


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--write", action="store_true")
    p.add_argument("--rebuild", action="store_true")
    a = p.parse_args()
    verify(a.root)
    meta, _ = match(a.root)
    raw = extract(a.root, meta, a.rebuild)
    a1, a2 = summary(raw, meta)
    save("coverage.csv", a1, a.write)
    save("markers.csv", a2, a.write)
    print(a1.to_string(index=False))
