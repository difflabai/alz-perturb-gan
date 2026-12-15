"""Exploratory replication across representations and human reference studies."""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from compare import HERE, ROOT, SIGNATURES, enroll, read

sys.path.insert(0, str(ROOT / "repurpose"))
# isort: off
from followup import neuron_assay
from measurements import opposition
# isort: on


def build(cache):
    import hashlib

    x, m = enroll()
    d = read(ROOT / "repurpose/contrasts.csv.gz").set_index("gene")
    s = read(HERE / "signatures.csv.gz")
    levels = read(HERE / "concentrations.csv.gz")
    with np.load(cache / "all.npz") as f:
        y = f["values"]
        if hashlib.sha256(y.tobytes()).hexdigest() != SIGNATURES:
            raise ValueError("Matrix")
        np.testing.assert_array_equal(f["genes"], d.index)
        take = pd.Index(f["ids"]).get_indexer(s.sig_id)
        if take.min() < 0:
            raise ValueError("Missing signature")
        vals = pd.DataFrame(y[take].astype(float))
    avg = vals.groupby([s.key, s.pert_dose]).mean()
    out = pd.DataFrame(
        {k: opposition(avg.to_numpy(), d[k].to_numpy()) for k in d}, index=avg.index
    ).reset_index()
    np.testing.assert_allclose(out.direct, levels.score, atol=1e-11)
    if m["study"] == "copd":
        ext = out[d.columns[2:]]
        out["positive"] = (ext > 0).sum(axis=1)
        out["median"] = ext.median(1)
    return out


def verify(a, params):
    t = read(HERE / "concentrations.csv.gz")
    s = read(HERE / "signals.csv.gz")
    keys = ["key", "pert_dose"]
    b = t.merge(s, on=keys, validate="1:1")
    assert len(b) == len(t) == len(s)
    np.testing.assert_allclose(b.direct, b.score, atol=1e-11)
    x = a[a.group.isin(["added", "original"])]
    listed = b.merge(
        x[["key", "name", "peak", "group", "inchikey"]], on="key", validate="m:1"
    )
    subset = listed[listed.pert_dose <= listed.peak].copy()
    old = read(ROOT / "repurpose/in_range.csv")
    previous = subset.merge(
        old[keys + ["separate"]], on=keys, validate="1:1", suffixes=("", "_prior")
    )
    assert len(previous) == len(old)
    np.testing.assert_allclose(previous.separate, previous.separate_prior, atol=1e-11)
    c = params["cutoff"]
    subset["support"] = (subset.direct > c) & (subset.growth == "clear")
    subset["pg_support"] = (subset.separate > c) & (subset.growth == "clear")
    if params["study"] == "copd":
        subset["consistent"] = (subset.positive >= 5) & (subset["median"] > 0.05)
    if params["study"] == "osteo":
        subset["consistent"] = subset.external > 0.05
    summary = subset.groupby("group").agg(
        measured=("key", "size"),
        rna=("outcome", lambda a: int((a == "pass").sum())),
        growth_and_rna=("support", "sum"),
        pg_growth_and_rna=("pg_support", "sum"),
    )
    print(summary)
    out = {"in_range.csv": subset}
    if params["study"] == "alz":
        assay = neuron_assay(x[["key", "name", "group", "inchikey"]])
        out["neurons.csv"] = assay[assay.ab42.notna()]
        print(out["neurons.csv"].groupby("group").joint.agg(["size", "sum"]))
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    if args.cache:
        from compare import encode

        (HERE / "signals.csv.gz").write_bytes(encode(build(args.cache)))
    for file, t in verify(*enroll()).items():
        raw = t.to_csv(index=False, float_format="%.15g").encode()
        if args.check:
            if (HERE / file).read_bytes() != raw:
                raise ValueError(file)
        else:
            (HERE / file).write_bytes(raw)
