"""Rebuild plate profiles and measure how disagreements depend on replication."""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from sampling import HIGH, KEY, ROOT, STUDY, UNIT, cuts, emit, read, verify


def pair_profiles(x, p, axis):
    # A centered cosine of the mean gene profile is nonlinear. Combine vectors
    # before scoring. One unordered pair gets one row, regardless of well count.
    from project import project

    left = []
    right = []
    for idx in p.groupby(KEY).indices.values():
        i, j = np.triu_indices(len(idx), 1)
        left.extend(idx[i])
        right.extend(idx[j])
    a = np.asarray(left, dtype=int)
    b = np.asarray(right, dtype=int)
    y = (
        p.iloc[a][[*KEY, "rna_plate"]]
        .reset_index(drop=True)
        .rename(columns={"rna_plate": "left"})
    )
    y["right"] = p.rna_plate.to_numpy()[b]
    for view in ["direct", "separate"]:
        cutoff = cuts()[view]
        scores = p[view].to_numpy()
        y[view] = np.concatenate(
            [
                project((x[i] + x[j]) * 0.5, axis[view].to_numpy())
                for i, j in zip(
                    np.array_split(a, max(1, len(a) // 1000)),
                    np.array_split(b, max(1, len(b) // 1000)),
                    strict=True,
                )
            ]
        )
        y[view + "_both"] = (scores[a] > cutoff) & (scores[b] > cutoff)
        y[view + "_neither"] = (scores[a] <= cutoff) & (scores[b] <= cutoff)
    return y


def build(folder):
    verify("PICKS.sha256")
    sys.path.insert(0, str(ROOT / "individual_wells"))
    from project import group, matrix, project, treatment, views
    from tables import rank

    w = read("../individual_wells/well_scores.csv.gz")
    sources = read(folder / "wells.csv")
    local = sources[sources.study.eq(STUDY)].reset_index(drop=True)
    pd.testing.assert_frame_equal(w[local.columns], local, check_exact=True)
    c = read(folder / "solvents.csv")
    c = c[c.study.eq(STUDY)].reset_index(drop=True)
    d = read("../repurpose/contrasts.csv.gz")
    z = matrix(folder, "instances", w.sample_id, d.gene)
    ctrl = matrix(folder, "controls", c.sample_id, d.gene)
    passed = w.qc_pass.eq(1)
    p, x = treatment(w, z, passed)
    if p.duplicated(UNIT).any():
        raise ValueError("Duplicated technical plate")
    p = p.join(views(x, d))
    p["rank"] = p.rna_plate.map(rank)
    p["idx"] = np.arange(len(p))
    u, b = group(c, ctrl, ["rna_plate", "rna_well"], c.qc_pass.eq(1))
    av, center = group(u, b, ["rna_plate"])
    p["controls"] = p.rna_plate.map(u.groupby("rna_plate").size()).fillna(0).astype(int)
    valid = p.controls.ge(4)
    idx = pd.Index(av.rna_plate).get_indexer(p.rna_plate[valid])
    if (idx < 0).any():
        raise ValueError("No controls")
    change = x[valid] - center[idx]
    for k in ["direct", "separate"]:
        p["adjusted_" + k] = np.nan
        p.loc[valid, "adjusted_" + k] = project(change, d[k].to_numpy())
    prev = read("../individual_wells/plates.csv.gz")
    p = p.sort_values([*KEY, "rank", "rna_plate"]).reset_index(drop=True)
    pd.testing.assert_frame_equal(
        p[prev.columns], prev, check_exact=False, rtol=1e-11, atol=1e-13
    )
    x = x[p.idx.to_numpy()]
    p = p.drop(columns=["idx"])
    codes = w.loc[passed, ["rna_plate", "project_code"]].drop_duplicates()
    if not codes.rna_plate.is_unique or codes.project_code.isna().any():
        raise ValueError("Project code")
    p["project"] = p.rna_plate.map(codes.set_index("rna_plate").project_code)
    if STUDY != "alz":
        from other_views import axis

        p = p.join(axis(x, d, STUDY))
    summary = read("../individual_wells/levels.csv.gz").set_index(KEY).sort_index()
    for view in ["direct", "separate"]:
        name = "first" if view == "direct" else "first_pg"
        np.testing.assert_allclose(
            summary[name], p.groupby(KEY)[view].first(), atol=1e-12
        )
    for mask, pre in [(None, ""), (p.groupby(KEY).cumcount().ge(1), "later_")]:
        lvl, vals = group(p, x, KEY, mask)
        t = lvl.join(views(vals, d, pre)).set_index(KEY)
        np.testing.assert_allclose(t, summary.loc[t.index, t.columns], atol=1e-12)
    parents = read("../parent_levels/current.csv")
    invalid = read("../available_peaks/material.csv")
    invalid = invalid[
        ~invalid.decision.isin(["consistent", "supported by earlier structure"])
    ][["key", "pert_id"]]
    bad = w.loc[passed].merge(invalid, on=["key", "pert_id"])[KEY].drop_duplicates()
    eligible = p.key.isin(parents.key) & ~p.key.isin(
        parents.loc[parents.gap.eq("material"), "key"]
    )
    eligible &= ~p.set_index(KEY).index.isin(pd.MultiIndex.from_frame(bad))
    plates = p[eligible].reset_index(drop=True)
    a = x[eligible.to_numpy()]
    tests = read("../shared_tests/tests.csv")
    high = tests[tests.scope.eq(HIGH)]
    inventory = (
        plates[plates.pert_dose.eq(10) & plates.key.isin(high.key)]
        .groupby("key")
        .size()
    )
    if not inventory.equals(high.set_index("key").plates_high.sort_index()):
        raise ValueError("High panel")
    pairs = pair_profiles(a, plates, d)
    return plates, pairs


def run(cache, check):
    p, pairs = build(cache)
    emit("plates.csv.gz", p, check)
    emit("plate_pairs.csv.gz", pairs, check)
    print(STUDY, len(p), len(pairs), p.key.nunique())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("cache", type=Path)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    run(args.cache.resolve(), not args.write)
