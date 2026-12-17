"""Recreate the common profiles from pinned public files in two separate stages."""

import argparse
import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from comparison import (
    ACCEPT,
    AXES,
    COLUMNS,
    OLD,
    PROJECTS,
    ROOT,
    STUDY,
    read,
    roster,
    save,
)

sys.path.insert(0, str(ROOT / "individual_wells"))
from project import group, matrix, project, treatment
from roster import REPOS
from tables import LEVEL, rank

CONTRASTS = {
    "copd": "ad42551f0fa67bd16e7efc183c036c92d4b8dd7403635c42b049772d8357ad85",
    "osteo": "3351d1749c9991a69bd9ae40bdabdb8babeaa1238d131e998c34754b465b1bb3",
    "alz": "b5f04677ec4e515e0f16e360ee674648d5e0ee5a97f955fa7ea9c0d95cbe73bc",
}
SOURCES = {
    "copd": "508f3275f3347f48cc3274878750af1d62eff5a0b353eca1a4ea65f03b6ca8f6",
    "osteo": "5f763e84fb6b81ffcaa767a9388bc27b472adeacb7eb274cccc09c1950608d4c",
    "alz": "e1100bae9a9a8c94f579d02e3f696863c254e3508c25f2ce07ef796dec38f54b",
}
WELLS = "841edd1cd160b47028af1f60c1d877a428d314be4ab47d5fe742b9248b0fb910"
CONTROLS = "114be0aa5728870614977dbc945902a197fe0cdfaaaa6dbc0dde9ff0f088a392"


def pinned(path, sha):
    if hashlib.sha256(path.read_bytes()).hexdigest() != sha:
        raise ValueError("Changed source " + str(path))
    return read(path)


def patterns():
    refs = {}
    for d in PROJECTS:
        frame = pinned(REPOS[d] / "repurpose/contrasts.csv.gz", CONTRASTS[d])
        if not refs:
            genes = frame.gene
        pd.testing.assert_series_equal(frame.gene, genes)
        for name in ("direct", "separate"):
            refs[name + "_" + d] = frame[name]
    refs = pd.DataFrame(refs)[AXES]
    shared = refs.notna().all(axis=1)
    if len(genes) != 978 or not genes.is_unique or shared.sum() != 872:
        raise ValueError("Gene alignment")
    return genes, refs.where(shared, axis=0)


def measure(x, refs):
    return np.stack([project(x, refs[name].to_numpy()) for name in AXES], axis=1)


def transfer(path, keys, dev, refs):
    old = read(OLD / "inputs.csv")
    out = []
    with np.load(path / STUDY / "other.npz", allow_pickle=False) as z:
        np.testing.assert_array_equal(z["keys"], old.key)
        if (
            hashlib.sha256(z["PC3"].tobytes() + z["MCF7"].tobytes()).hexdigest()
            != SOURCES[STUDY]
        ):
            raise ValueError("Different cell-line scores")
        for line in ("PC3", "MCF7"):
            values = z[line].astype(float)
            take = np.isfinite(values).all(axis=1)
            if not np.array_equal(take, old[line].notna()):
                raise ValueError("Unregistered cell profile")
            frame = pd.DataFrame(measure(values[take], refs), columns=AXES)
            frame["key"] = old.key[take].to_numpy()
            frame["line"] = line
            out.append(frame[frame.key.isin(set(keys) | set(dev))])
    return pd.concat(out, ignore_index=True)[["key", "line", *AXES]]


def split_means(p, z, refs):
    first = p["rank"].eq(p.groupby(LEVEL)["rank"].transform("min")).to_numpy()
    a, x = group(p, z, LEVEL, first)
    b, y = group(p, z, LEVEL, ~first)
    pd.testing.assert_frame_equal(a, b)
    return a.join(
        pd.DataFrame(
            np.column_stack([measure(x, refs), measure(y, refs)]), columns=COLUMNS
        )
    )


def pairs(cache, listed, genes, refs, evaluate):
    w = pinned(cache / "wells.csv", WELLS)
    w = w[w.study.eq(STUDY) & w.key.isin(listed.key) & w.qc_pass.eq(1)]
    if evaluate:
        m = read(ROOT / "available_peaks/material.csv")
        ok = set(map(tuple, m.loc[m.decision.isin(ACCEPT), ["key", "pert_id"]].values))
        if not set(map(tuple, w[["key", "pert_id"]].values)) <= ok:
            raise ValueError("Unresolved identifier")
    counts = w.groupby(LEVEL).rna_plate.nunique().rename("plates").reset_index()
    high = counts[counts.pert_dose == 10]
    pd.testing.assert_frame_equal(
        high[["key", "plates"]].reset_index(drop=True), listed[["key", "plates"]]
    )
    if evaluate:
        lower = (
            counts[(counts.pert_dose < 10) & (counts.plates >= 2)]
            .sort_values(LEVEL)
            .drop_duplicates("key", keep="last")
        )
        high = pd.concat([high, lower], ignore_index=True)
    w = w.merge(high, on=LEVEL, validate="m:1")
    v = matrix(cache, "instances", w.sample_id, genes)
    p, z = treatment(w, v, w.qc_pass.eq(1))
    p["rank"] = p.rna_plate.map(rank)
    p["direct"] = project(z, read(OLD / "contrasts.csv.gz").direct.to_numpy())
    # Match only the requested subset, never project the other panel during training.
    old = read(
        ROOT / "individual_wells/plates.csv.gz",
        usecols=["key", "pert_dose", "rna_plate", "direct", "rank"],
    )
    control = (
        old.merge(high[LEVEL], on=LEVEL, validate="m:1")
        .sort_values([*LEVEL, "rna_plate"])
        .reset_index(drop=True)
    )
    pd.testing.assert_frame_equal(p[control.columns], control, rtol=1e-10, atol=1e-12)
    raw = split_means(p, z, refs).merge(high, on=LEVEL, validate="1:1")
    if len(raw) != len(high):
        raise ValueError("Lost measurement")
    if not evaluate:
        return raw, None
    c = pinned(cache / "solvents.csv", CONTROLS)
    c = c[c.study.eq(STUDY) & c.qc_pass.eq(1) & c.rna_plate.isin(p.rna_plate)]
    ctrl, x = group(
        c, matrix(cache, "controls", c.sample_id, genes), ["rna_plate", "rna_well"]
    )
    base, u = group(ctrl, x, ["rna_plate"])
    p["n"] = p.rna_plate.map(ctrl.rna_plate.value_counts()).fillna(0)
    take = p.groupby(LEVEL).n.transform("min").ge(4) & p.pert_dose.eq(10)
    lookup = pd.Index(base.rna_plate).get_indexer(p.rna_plate[take])
    if min(lookup) < 0:
        raise ValueError("Missing control")
    adjusted = split_means(p[take].reset_index(drop=True), z[take] - u[lookup], refs)
    return raw, adjusted


def main():
    q = argparse.ArgumentParser()
    q.add_argument("stage", choices=("development", "listed"))
    q.add_argument("wells", type=Path)
    q.add_argument("--products", type=Path)
    q.add_argument("--check", action="store_true")
    args = q.parse_args()
    dev, test = roster()
    genes, refs = patterns()
    scoring = args.stage == "listed"
    if scoring:
        from learn import check_lock

        check_lock()
    else:
        if not args.products:
            q.error("Provide --products for PC3 and MCF7")
        save(
            "other.csv.gz", transfer(args.products, test.key, dev.key, refs), args.check
        )
        save("patterns.csv.gz", refs.join(genes).dropna()[["gene", *AXES]], args.check)
    out, adj = pairs(args.wells, test if scoring else dev, genes, refs, scoring)
    save(args.stage + ".csv.gz", out, args.check)
    if scoring:
        save("adjusted.csv.gz", adj, args.check)
    print(STUDY, args.stage, len(out))


if __name__ == "__main__":
    main()
