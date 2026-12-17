"""Read only independent THP-1 log fold changes and registered development inputs."""

import argparse
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

from study import OLD, STUDY, digest, read, roster, save

IDENTITY = "b96f63e810a7294328c8766f022639312b44548ec01f1f3f60f98531a52820e4"
MATRIX = "4c9d51eed3e60ea8132224dcf2460df675a29dd32194c50b9d7cb039c2ea7636"


def normalize(x, ok):
    v = np.where(ok, x, 0.0)
    n = ok.sum(axis=1)
    centered = np.where(
        ok, v - v.sum(axis=1, keepdims=True) / np.maximum(1, n[:, None]), 0.0
    )
    norm = np.linalg.norm(centered, axis=1, keepdims=True)
    return np.divide(centered, norm, out=np.zeros_like(centered), where=norm > 0)


def project(m, a):
    if a.shape != (m.shape[1], 2) or len(a) < 800 or not np.isfinite(a).all():
        raise ValueError("Invalid genes")
    mask = np.isfinite(m)
    n = mask.sum(axis=1)
    features = normalize(m, mask)
    scores = np.stack(
        [-(features * normalize(axis[None, :], mask)).sum(axis=1) for axis in a.T],
        axis=1,
    )
    good = (n * 10 >= 9 * m.shape[1]) & (np.linalg.norm(features, axis=1) > 0)
    scores[~good] = np.nan
    features[~good] = 0.0
    return n, good, scores, features


def extract(matrix, registry, work, check):
    if digest(matrix) != MATRIX or digest(registry) != IDENTITY:
        raise ValueError("Unrecognized archive")
    t = roster()
    g = read(registry)
    x = (
        t[["key", "inchikey"]]
        .merge(g[["key", "inchikey", "CID"]], on=["key", "inchikey"], validate="1:m")
        .sort_values("CID")
        .reset_index(drop=True)
    )
    if len(x) != g.key.isin(t.key).sum() or not x.CID.is_unique:
        raise ValueError("Keys changed")
    a = read(OLD / "contrasts.csv.gz").set_index("gene")[["direct", "separate"]]
    if (
        not a.index.is_unique
        or len(a) != 978
        or not a.direct.isna().equals(a.separate.isna())
    ):
        raise ValueError("Gene order")
    with h5py.File(matrix, "r") as h:
        raw = pd.Index(h["obs/_index"].asstr()[:])
        genes = pd.Index(h["var/_index"].asstr()[:])
        if (
            len(raw) != 12377
            or not raw.is_unique
            or not raw.str.fullmatch(r"[0-9]+::THP-1::24h::10000\.0").all()
            or len(genes) != 19161
            or not genes.is_unique
        ):
            raise ValueError("Dose, duration or identifiers")
        ids = raw.str.split("::").str[0].astype(int)
        names = a.dropna().index.intersection(genes, sort=False)
        rows = ids.get_indexer(x.CID)
        cols = genes.get_indexer(names)
        obj = h["layers/logFC"]
        if obj.shape != (len(ids), len(genes)) or min(rows) < 0 or min(cols) < 0:
            raise ValueError("Matrix orientation")
        m = np.stack([obj[i, :][cols] for i in rows]).astype(float)
    n, usable, s, z = project(m, a.loc[names].to_numpy())
    x["usable"] = usable
    x["genes"] = n
    x["total"] = len(names)
    x[["direct", "separate"]] = s
    q = x.groupby("key").agg(
        ids=("CID", "size"),
        used=("usable", "sum"),
        fewest=("genes", "min"),
        most=("genes", "max"),
        direct=("direct", "mean"),
        separate=("separate", "mean"),
    )
    p = t[["key", "name", "role", "family", "fold"]].join(q, on="key", validate="1:1")
    p[["ids", "used"]] = p[["ids", "used"]].fillna(0).astype(int)
    v = np.zeros((len(t), len(names)), dtype=float)
    np.add.at(v, pd.Index(p.key).get_indexer(x.key), z)
    v /= np.maximum(1, p.used.to_numpy()[:, None])
    if not np.array_equal(
        p.used.gt(0), np.linalg.norm(v, axis=1) > 0
    ) or not np.array_equal(p.used.gt(0), p.direct.notna()):
        raise ValueError("Missing score")
    work.mkdir(exist_ok=True, parents=True)
    np.savez(
        work / (STUDY + ".npz"),
        profile=v,
        keys=t.key.to_numpy(str),
        gene=names.to_numpy(str),
    )
    save(x, "by_id.csv", check)
    save(p, "profiles.csv", check)
    print(
        STUDY,
        "landmarks",
        len(names),
        p.groupby("role")
        .agg(
            n=("key", "size"),
            available=("direct", "count"),
            matched=("fewest", "count"),
        )
        .to_dict(),
    )


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("matrix", type=Path)
    a.add_argument("registry", type=Path)
    a.add_argument("work", type=Path)
    a.add_argument("--check", action="store_true")
    extract(**vars(a.parse_args()))
