"""Verify the selected Table S3 measurements before joining by full parent key."""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from openpyxl import load_workbook
from rdkit import Chem

import first_fit as f
from first_read import LAB, P, s, save, stamp

sys.path.insert(0, str(LAB))
import structures as st
from confirmation import S3_SHA256

RESULT = LAB / "results"
COLS = ["confirm_tau1", "confirm_tau2", "confirm_viability1", "confirm_viability2"]


def names(t):
    return [Chem.MolToInchiKey(Chem.MolFromSmiles(k)) for k in t]


def panel(src):
    if stamp(src) != S3_SHA256:
        raise ValueError("Wrong Table S3")
    book = load_workbook(src, read_only=True, data_only=True)
    ids = s.read(LAB / "pubchem.csv").set_index("cas", verify_integrity=True)
    records = []
    total = 0
    try:
        for row in book.active.iter_rows(min_row=10, values_only=True):
            total += 1
            cas = st.registry_number(row[1])
            if (
                cas not in ids.index
                or ids.at[cas, "n_matches"] != 1
                or None in row[10:14]
            ):
                continue
            parent = st.parent_structure(ids.at[cas, "smiles"])
            if parent:
                records.append([parent, *row[10:14]])
    finally:
        book.close()
    v = (
        pd.DataFrame(records, columns=["parent", *COLS])
        .groupby("parent")[COLS]
        .median()
        .reset_index()
    )
    if total != 96 or len(records) != 83:
        raise ValueError("Coverage changed")
    v["key"] = names(v.parent)
    if not v.key.is_unique:
        raise ValueError("Ambiguous parent")
    return v


def verify(out, t):
    ref = s.table(RESULT / "confirmation_subset.csv").sort_values(
        "parent", ignore_index=True
    )
    if (
        len(out) != 80
        or not out.key.is_unique
        or not set(out.key) <= set(t.key)
        or not out.parent.is_unique
    ):
        raise ValueError("Different confirmation roster")
    for c in ["parent", "name", "cas", "confirmation_repeat_positive"]:
        np.testing.assert_array_equal(out[c], ref[c])
    np.testing.assert_array_equal(out.key, names(out.parent))
    np.testing.assert_allclose(out[COLS], ref[COLS], rtol=5.1e-9, atol=1e-12)
    if not np.isfinite(out[COLS].to_numpy()).all():
        raise ValueError("Missing reading")
    m, n, v, w = out[COLS].to_numpy().T
    np.testing.assert_array_equal(
        out.confirmation_repeat_positive,
        (np.maximum(m, n) < -2) & (np.minimum(v, w) >= -1),
    )


def damaged(t):
    a = s.table(RESULT / "neurite_overlap.csv")
    a["key"] = names(a.parent)
    if (
        a.key.nunique() != 119
        or not set(a.key) <= set(t.key)
        or not a.effect.isin(
            ["cytotoxic", "growth_inhibiting", "growth_promoting"]
        ).all()
    ):
        raise ValueError("Neuron survey changed")
    a["readout"] = a.effect + " at " + a.nominal_uM.astype(str)
    return a.groupby("key").agg(
        neuron=("readout", " | ".join),
        damage=("effect", lambda a: (a == "cytotoxic").any()),
    )


def run(src, check):
    t, _, _, _ = f.frozen()
    z = s.table(s.WIDE / "outcomes.csv")
    q = (
        panel(src)
        .merge(z[["key", "cas", "name"]], on="key", validate="1:1")
        .sort_values("parent", ignore_index=True)
    )
    a, b, v, w = q[COLS].to_numpy().T
    q["confirmation_repeat_positive"] = (np.maximum(a, b) < -2) & (
        np.minimum(v, w) >= -1
    )
    verify(q, t)
    save("confirmation.csv", q, check)
    verify(s.table(P / "confirmation.csv"), t)
    h = damaged(t)
    save("neuron.csv", h.reset_index(), check)
    save(
        "source.json",
        {
            "table": S3_SHA256,
            "existing": stamp(RESULT / "confirmation_subset.csv"),
            "survey": stamp(RESULT / "neurite_overlap.csv"),
            "inputs": stamp(P / "lock.json"),
            "confirmation": stamp(P / "confirmation.csv"),
            "neurons": stamp(P / "neuron.csv"),
        },
        check,
    )
    print(len(q), q.confirmation_repeat_positive.sum(), len(h))


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("src", type=Path)
    a.add_argument("--check", action="store_true")
    run(**vars(a.parse_args()))
