"""Audit structures and disjoint training and reserved populations before model use."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from secondary import library, molecule, outcomes, publish, verify

DIGESTS = {
    "agents": "2c29408e0fc01edd435faabb3fb300465d4fb382cc42647ca4602cc911efe90b",
    "assays": "75eb4c81106e516e5803234a5c3163b451abde93125cd7c6527ed0686b21c6b7",
}


def read_cache(folder, name):
    path = verify(folder / f"sutherland_{name}.csv.gz", DIGESTS[name])
    return pd.read_csv(
        path, keep_default_na=False, na_values=[""], float_precision="round_trip"
    )


def identities(folder):
    g = read_cache(folder, "agents")
    keys = [molecule(s) for s in g.smiles.fillna("")]
    g[["key", "parent", "full", "group"]] = pd.DataFrame(keys)
    g["linked"] = (
        g.prodrug.notna()
        | g.drug_id.isin(g.prodrug.dropna())
        | g.clinical.str.lower().isin(["leflunomide", "nabumetone"])
    )
    g["unambiguous"] = g.key.ne("") & ~g.key.duplicated(False) & g.workbook_key.notna()
    assert g.drug_id.is_unique
    return g


def adjudicate(op, value, threshold):
    # A censored lower bound equal to the limit excludes an event.
    return np.where(
        (op == "=") & (value <= threshold),
        1.0,
        np.where(
            ((op == "=") & (value > threshold)) | ((op == ">") & (value >= threshold)),
            0.0,
            np.nan,
        ),
    )


def tables(folder, open_labels=False):
    ref = library()
    g = identities(folder)
    held = set(ref.key)
    g["held"] = g.key.isin(held) | g.workbook_key.str[:14].isin(held)
    match = g.full.isin(ref.full)
    g["eligible"] = g.unambiguous & (~g.held | match)
    candidates = g.loc[g.held & g.eligible].copy().sort_values("key")
    assert candidates.key.is_unique
    assert not set(candidates.key) - held
    reference = ref[["disease", "panel", "name", "key", "full"]].drop_duplicates()
    match_table = reference.merge(
        g[["key", "full", "clinical", "unambiguous", "eligible"]].rename(
            columns={"full": "source_full"}
        ),
        on="key",
        how="left",
    )
    match_table["exact_parent"] = match_table.full.eq(match_table.source_full)
    raw = read_cache(folder, "assays")
    assert (
        set(raw.op) == {">", "="}
        and raw.preferred.dtype == bool
        and set(raw.mechanism.dropna()) == {1}
    )
    assert raw.assay.nunique() == raw.label.nunique() == 168
    if not open_labels:
        # Remove every record for a reserved structure. A raw assay identity can also be linked to a different drug ID.
        raw = raw.loc[
            ~raw.drug_id.isin(g.loc[g.held, "drug_id"])
            & ~raw.source_key.str[:14].isin(held)
        ].copy()
    else:
        raw = raw.loc[raw.drug_id.isin(candidates.drug_id)].copy()
    f = raw.merge(g, on="drug_id", how="left", validate="many_to_one")
    assert len(f) == len(raw)
    steps = {
        "records": np.ones(len(f), bool),
        "preferred": f.preferred,
        "exact": f.match.eq("exact"),
        "key_agrees": f.source_key.eq(f.workbook_key),
        "unique_parent": f.eligible,
        "unannotated": f.mechanism.isna(),
    }
    report = []
    for label, idx in steps.items():
        f = f.loc[idx if label == "records" else idx.loc[f.index]]
        report.append(
            {
                "step": label,
                "assays": f.assay.nunique(),
                "parents": f.key.nunique(),
                "records": len(f),
            }
        )
    assert (f.held == open_labels).all()
    assert f.ac50.gt(0).all() and not f.duplicated(["key", "assay"]).any()
    f = f.copy()
    f["positive"] = adjudicate(f.op, f.ac50, 1.0)
    if not open_labels:
        assert not set(f.key) & held
        assert not set(f.source_key.str[:14]) & held
    return f, candidates, match_table, pd.DataFrame(report)


def clinical(folder):
    g = identities(folder)
    data, _ = outcomes(folder)
    h = g.merge(
        data[
            [
                "row",
                "key",
                "total_uM",
                "free_uM",
                "copied",
                "usable",
                "relation",
                "peak_source",
                "ppb_source",
            ]
        ],
        on=["row", "key"],
        how="inner",
        validate="one_to_one",
    )
    h["active"] = h.usable & ~h.linked & h.unambiguous
    return h


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    t, u, m, s = tables(args.folder)
    print(s.to_string(index=False))
    print("Held exact parents", len(u), "of", m.key.nunique())
    print("Scaffolds", u.group.nunique(), "training", t.group.nunique())
    print(
        "eligible per project",
        m.loc[m.eligible.eq(True)].groupby("disease").key.nunique(),
    )
    print(t.positive.value_counts(dropna=False))
    publish({"train_audit": s, "alignment": m}, args.write)
