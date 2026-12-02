"""Check fixed out-of-fold scores against later measurements in the selected Table S3."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from openpyxl import load_workbook

from structures import parent_structure, registry_number

S3_SHA256 = "110a134f996e7ecff05734b71c51ff47a1c0f9572b77d13c6d2cdcad03b27722"


def run(workbook, snapshot, output):
    assert hashlib.sha256(workbook.read_bytes()).hexdigest() == S3_SHA256
    book = load_workbook(workbook, read_only=True, data_only=True)
    identities = pd.read_csv(snapshot, keep_default_na=False).set_index("cas")
    rows = []
    total = 0
    for row in book.active.iter_rows(min_row=10, values_only=True):
        total += 1
        cas = registry_number(row[1])
        if cas not in identities.index or identities.at[cas, "n_matches"] != 1:
            continue
        if None in row[10:14]:
            continue
        parent = parent_structure(identities.at[cas, "smiles"])
        if parent:
            rows.append([parent, *row[10:14]])
    book.close()
    columns = [
        "confirm_tau1",
        "confirm_tau2",
        "confirm_viability1",
        "confirm_viability2",
    ]
    confirm = (
        pd.DataFrame(rows, columns=["parent", *columns])
        .groupby("parent")[columns]
        .median()
    )
    oof = pd.read_csv(output / "retest_predictions.csv", index_col="parent")
    panel = confirm.join(oof, how="inner").sort_index()
    a, b, v, w = panel[columns].to_numpy().T
    panel["confirmation_repeat_positive"] = (np.maximum(a, b) < -2) & (
        np.minimum(v, w) >= -1
    )
    results = {
        "source_rows": total,
        "mapped_complete_rows": len(rows),
        "overlapping_parents": len(panel),
        "confirmation_repeat_positives": int(panel.confirmation_repeat_positive.sum()),
        "methods": {},
    }
    for name in (
        "trained_first_measurement",
        "first_measurement_margin",
        "tau_alone",
        "chemistry_network_only",
    ):
        shortlist = panel.sort_values(name, ascending=False, kind="stable").iloc[:10]
        results["methods"][name] = int(shortlist.confirmation_repeat_positive.sum())
        panel[name + "_confirm_top10"] = panel.index.isin(shortlist.index)
    (output / "confirmation.json").write_text(json.dumps(results, indent=2) + "\n")
    panel.to_csv(output / "confirmation_subset.csv", float_format="%.9g")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for n in ("workbook", "snapshot", "output"):
        p.add_argument(n, type=Path)
    a = p.parse_args()
    run(a.workbook, a.snapshot, a.output)
