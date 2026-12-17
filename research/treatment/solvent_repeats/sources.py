"""Check every solvent position and cell label in the public 24-hour archive."""

import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
STUDY = json.loads((ROOT / "repurpose/freeze.json").read_text())["study"]
CELL = {"copd": "A549", "osteo": "THP1", "alz": "NPC"}[STUDY]
DIGEST = "2676189e8ea4a4cfdafc6c7e1b9f1776f4459ebfe4f79f6a736c3f3a732d3249"
LABEL = "cell_mfc_name"
UNIT = ["key", "pert_dose"]
ID = UNIT + ["rna_plate"]
WELL = ["rna_plate", "rna_well"]
GROUP = UNIT + ["pert_id", LABEL, "rna_well"]
SOURCE = [
    "individual_wells/solvent_wells.csv.gz",
    "wider_plates/solvents.csv.gz",
    "repeat_pattern/cell_labels.csv",
    "quality/wells.csv.gz",
    "equal_repeats/plates.csv.gz",
    "equal_repeats/levels.csv.gz",
    "equal_repeats/testing.csv",
    "growth_transfer/families.csv",
    "individual_wells/cutoffs.csv",
    "repeat_pattern/choices.csv",
    "repeat_pattern/lock.json",
    "repeat_pattern/models.csv",
    "repeat_pattern/forecasts.csv.gz",
]


def read(f, **kw):
    return pd.read_csv(
        HERE / f,
        low_memory=False,
        float_precision="round_trip",
        keep_default_na=False,
        **kw,
    )


def dump(f, t, check):
    buf = t.to_csv(index=False, lineterminator="\n", float_format="%.17g").encode()
    path = HERE / f
    if check:
        a = (
            gzip.decompress(path.read_bytes())
            if f.endswith(".gz")
            else path.read_bytes()
        )
        if a != buf:
            raise ValueError("Verify " + f)
    else:
        path.write_bytes(gzip.compress(buf, mtime=0) if f.endswith(".gz") else buf)


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def verify_source():
    for line in (HERE / "INPUT.sha256").read_text().splitlines():
        digest, f = line.strip().split("  ")
        if sha(HERE / f) != digest:
            raise ValueError("Changed input " + f)
    if (HERE / "INPUT.sha256").read_text() != "".join(
        sha(ROOT / f) + "  ../" + f + "\n" for f in SOURCE
    ):
        raise ValueError("Inventory incomplete")


def index(path):
    if sha(path) != DIGEST:
        raise ValueError("LINCS 2020 instinfo_beta.txt")
    x = read("../wider_plates/solvents.csv.gz")
    z = read("../repeat_pattern/cell_labels.csv")
    attr = [*WELL, "project_code", "sample_id", "qc_pass"]
    want = set(x.sample_id)
    rows = []
    cols = attr + [
        "pert_id",
        "pert_type",
        "pert_time",
        "pert_time_unit",
        "cell_iname",
        LABEL,
    ]
    with path.open(encoding="utf-8", newline="") as f:
        it = csv.reader(f, delimiter="\t")
        head = next(it)
        idx = [head.index(c) for c in cols]
        k = head.index("sample_id")
        for a in it:
            if a[k] in want:
                rows.append([a[j] for j in idx])
    data = pd.DataFrame(rows, columns=cols)
    data.qc_pass = pd.to_numeric(data.qc_pass)
    if not (
        data.pert_id.eq("DMSO")
        & data.pert_type.eq("ctl_vehicle")
        & pd.to_numeric(data.pert_time).eq(24)
        & data.pert_time_unit.eq("h")
        & data.cell_iname.eq(CELL)
    ).all():
        raise ValueError("Solvent identity")
    j = data.merge(x[attr], on=attr, validate="1:1")
    j = j.merge(
        z[["rna_plate", "project_code", LABEL, "cell_iname"]],
        on=["rna_plate", "project_code", LABEL, "cell_iname"],
        validate="m:1",
    )
    if not len(want) == len(j) == len(x) == len(data):
        raise ValueError(("Metadata", len(want), len(j)))
    return j.groupby([*WELL, LABEL, "project_code"], as_index=False).agg(
        records=("sample_id", "size"), accepted=("qc_pass", "sum")
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("metadata", type=Path)
    p.add_argument("--check", action="store_true")
    cfg = p.parse_args()
    if not cfg.check:
        (HERE / "INPUT.sha256").write_text(
            "".join(sha(ROOT / f) + "  ../" + f + "\n" for f in SOURCE)
        )
    verify_source()
    results = index(cfg.metadata)
    print(STUDY, len(results), results.accepted.sum(), results.accepted.gt(0).sum())
    dump("solvent_labels.csv.gz", results, cfg.check)
