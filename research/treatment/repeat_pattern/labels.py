"""Verify specific cell labels from each original sample rather than parsing plate names."""

import argparse
import csv
from pathlib import Path

import pandas as pd

from data import STUDY, file_sha, read, write

DIGEST = "2676189e8ea4a4cfdafc6c7e1b9f1776f4459ebfe4f79f6a736c3f3a732d3249"


def index(path):
    if file_sha(path) != DIGEST:
        raise ValueError("Use LINCS 2020 instinfo_beta.txt")
    sources = [
        read(
            "../" + f + "/wells.csv.gz",
            usecols=[
                "sample_id",
                "rna_plate",
                "rna_well",
                "qc_pass",
                "pert_id",
                "project_code",
            ],
        )
        for f in ("quality", "wider_plates")
    ]
    audit = pd.concat(sources)
    assert audit.groupby("sample_id").nunique().max().max() == 1
    audit = audit.drop_duplicates()
    want = set(audit.sample_id)
    rows = []
    cell = {"alz": "NPC", "copd": "A549", "osteo": "THP1"}[STUDY]
    with path.open(encoding="utf-8", newline="") as fh:
        reader = csv.reader(fh, delimiter="\t")
        cols = next(reader)
        g = cols.index("sample_id")
        which = [
            cols.index(s)
            for s in [
                *audit.columns,
                "cell_iname",
                "cell_mfc_name",
                "pert_time",
                "pert_time_unit",
                "pert_dose_unit",
                "pert_type",
            ]
        ]
        for a in reader:
            if a[g] in want:
                rows.append([a[j] for j in which])
    obs = pd.DataFrame(rows, columns=[cols[j] for j in which])
    if not obs.sample_id.is_unique or set(obs.sample_id) != want:
        raise ValueError("unmatched")
    obs["qc_pass"] = obs.qc_pass.astype(int)
    pd.testing.assert_frame_equal(
        obs[audit.columns].sort_values("sample_id", ignore_index=True),
        audit.sort_values("sample_id", ignore_index=True),
    )
    if (
        set(obs.cell_iname) != {cell}
        or set(obs.pert_time.astype(float)) != {24}
        or set(obs.pert_time_unit) != {"h"}
        or set(obs.pert_dose_unit) != {"uM"}
        or set(obs.pert_type) != {"trt_cp"}
    ):
        raise ValueError("panel")
    if (
        obs.cell_mfc_name.isin(["", "-666"]).any()
        or obs.groupby("rna_plate").cell_mfc_name.nunique().max() != 1
    ):
        raise ValueError("ambiguous label")
    a = (
        obs.groupby(["rna_plate", "cell_iname", "cell_mfc_name", "project_code"])
        .agg(samples=("sample_id", "size"), passing=("qc_pass", "sum"))
        .reset_index()
    )
    assert len(a) == a.rna_plate.nunique() and a.samples.sum() == len(want)
    return a


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("metadata", type=Path)
    p.add_argument("--check", action="store_true")
    cfg = p.parse_args()
    result = index(cfg.metadata)
    write("cell_labels.csv", result, cfg.check)
    print(STUDY, len(result), result.cell_mfc_name.nunique(), result.samples.sum())
