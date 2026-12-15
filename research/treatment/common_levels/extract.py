"""Recover public measurement metadata and compare external culture media.

All molecular/scoring imports are optional for computing reports from the frozen extracts.
"""

import argparse
import hashlib
import io
import os
import sys
import zipfile
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from rdkit import rdBase

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(ROOT / "repurpose"), str(ROOT / "extended")]
from compare import read
from measurements import opposition, read_matrix
from roster import catalogue

TARGET = {"copd": "A549", "osteo": "THP1", "alz": "NPC"}
SITES = dict(zip(TARGET, ("LUNG", "BONE", "NEURON"), strict=True))
MEDIA = "b164e281a581eb98f62a7c187461ee97a54e63a83a8eda71e83a59d4ddff692e"


def extract(out):
    structures = read(out / "ext/parents.csv")
    with rdBase.BlockLogs():
        lib = catalogue.library()
    info = catalogue.info()
    archive = Path(os.environ["LINCS"]) / "cp_coeff_mat.gctx"
    with h5py.File(archive) as f:
        ids = f["0/META/COL/id"][:].astype(str).ravel()
    assert len(ids) == len(set(ids)) == 718157
    q = info[
        info.sig_id.isin(ids)
        & info.cell_iname.isin(TARGET.values())
        & info.pert_dose.gt(0)
        & info.pert_dose.le(10)
    ].copy()
    q = q.merge(lib, on="pert_id", validate="m:1").rename(columns={"key": "inchikey"})
    q["study"] = q.cell_iname.map({v: k for k, v in TARGET.items()})
    q = q.merge(structures, on="inchikey", validate="m:1")
    paths = [
        Path(os.environ[var]) / "research/treatment/extended/enrolled.csv"
        for var in SITES.values()
    ]
    listed = pd.concat(
        [read(p).assign(study=k) for k, p in zip(SITES, paths, strict=True)]
    )
    listed = listed[listed.group.isin(["original", "added"])]
    q = q.merge(
        listed[["name", "study", "inchikey", "key"]],
        on=["name", "study", "inchikey", "key"],
        validate="m:1",
    )
    assert q.sig_id.is_unique and len(listed) == 1051
    (out / "early").mkdir(exist_ok=True)
    q.to_csv(out / "early/profile_ids.csv.gz", index=False, float_format="%.17g")


def calibration(path, listed):
    archive = path / "media/toxics-13-00439-s001.zip"
    if hashlib.sha256(archive.read_bytes()).hexdigest() != MEDIA:
        raise ValueError("Source changed")
    with zipfile.ZipFile(archive) as z:
        src = next(f for f in z.namelist() if f.endswith(".xlsx"))
        book = pd.ExcelFile(io.BytesIO(z.read(src)))
    first = pd.read_excel(book, "Table S2", header=2)
    obs = pd.read_excel(book, "Table S4", header=2)
    obs["row"] = obs.index + 4
    obs = obs.loc[
        obs["Endpoint "].eq("Ratios of free to nominal concentration")
        & ~obs.Reference.str.contains("Fish ", na=False)
    ].copy()
    first = first.loc[first.SMILES.notna() & first.Compound.notna()].copy()
    with rdBase.BlockLogs():
        first["structure"] = first.SMILES.map(catalogue.parent_key)
    ref = first[["Compound", "structure"]].drop_duplicates()
    # A name is a join inside that workbook only. Final identity requires the
    # normalized full structure, including any stereochemistry.
    linked = obs.merge(ref, left_on="Chemical", right_on="Compound")
    z = linked.merge(
        listed[["inchikey", "key", "name"]],
        left_on="structure",
        right_on="inchikey",
        validate="m:1",
    )
    assert z["row"].is_unique
    result = z[
        ["row", "key", "name", "structure", "Reference", "Observed Value"]
    ].copy()
    result.columns = ["source_row", "key", "name", "inchikey", "matrix", "available"]
    assert result.available.gt(0).all()
    return result.sort_values("source_row")


def timing(cache, study, listed):
    meta = read(cache / "early/profile_ids.csv.gz")
    m = meta[meta.study.eq(study)].copy()
    controls = m[m.pert_time.eq(24) & m.qc_pass.eq(1)]
    archive = read(ROOT / "extended/signatures.csv.gz")
    archive = archive[archive.key.isin(listed.key)]
    assert sorted(controls.sig_id) == sorted(archive.sig_id)
    src = m[m.qc_pass.eq(1) & m.pert_time.ne(24) & m.pert_time.gt(0)]
    return src[
        ["key", "name", "sig_id", "cell_iname", "pert_time", "pert_dose"]
    ].sort_values("sig_id")


def trace():
    # Retrieve all matching records in the same target cells before applying QC.
    plan = read(HERE / "review.csv")
    new = plan.loc[plan.additional_tests.eq(1)]
    assert set(new.name) == {"secnidazole", "bortezomib"}
    eligible = read(ROOT / "extended/signatures.csv.gz")
    eligible = eligible[eligible.key.isin(new.key)]
    assert len(eligible) == 2
    meta = catalogue.info()
    t = meta[
        meta.pert_time.eq(24)
        & meta.cell_iname.eq("THP1")
        & meta.pert_dose.gt(0)
        & meta.pert_dose.le(10)
    ]
    t = t.merge(eligible[["pert_id", "key", "name"]], on="pert_id", validate="m:1")
    t = t.sort_values(["key", "pert_dose", "sig_id"]).reset_index(drop=True)
    folder = Path(os.environ["LINCS"])
    with h5py.File(folder / "cp_coeff_mat.gctx") as h:
        ids = h["0/META/COL/id"][:].astype(str).ravel()
    t["archived"] = t.sig_id.isin(ids)
    t["in_range"] = t.pert_dose.le(t.key.map(new.set_index("key").low_peak))
    t["eligible"] = t.sig_id.isin(eligible.sig_id)
    assert t.eligible.eq(t.archived & t.qc_pass.eq(1)).all()
    ref = read(ROOT / "repurpose/contrasts.csv.gz").set_index("gene")
    mask = t.archived
    features = read_matrix(
        folder, t.loc[mask, "sig_id"].to_numpy(str), ref.index.to_numpy(str)
    ).to_numpy(float)
    for col in ref:
        t.loc[mask, col] = opposition(features, ref[col].to_numpy(float))
    obs = read(ROOT / "extended/signals.csv.gz")
    sel = t[t.eligible].merge(obs, on=["key", "pert_dose"], validate="1:1")
    assert len(sel) == 2
    for col in ref:
        np.testing.assert_allclose(sel[col + "_x"], sel[col + "_y"], atol=1e-11)
    return t[
        [
            "key",
            "name",
            "pert_id",
            "sig_id",
            "cell_iname",
            "pert_dose",
            "nsample",
            "tas",
            "is_hiq",
            "qc_pass",
            "archived",
            "in_range",
            "eligible",
            *ref.columns,
        ]
    ]


def run(args):
    import json

    study = json.loads((ROOT / "extended/summary.json").read_text())["study"]
    if args.prepare:
        extract(args.cache)
    x = read(ROOT / "extended/enrolled.csv")
    listed = x[x.group.isin(["original", "added"])]
    files = {
        "media.csv": calibration(args.cache, listed),
        "times.csv": timing(args.cache, study, listed),
    }
    if study == "osteo":
        files["trace.csv"] = trace()
    for key, frame in files.items():
        print(key, len(frame), frame.key.nunique())
        data = frame.to_csv(index=False, float_format="%.15g").encode()
        if args.check:
            if (HERE / key).read_bytes() != data:
                raise ValueError(key)
        else:
            (HERE / key).write_bytes(data)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("--prepare", action="store_true")
    p.add_argument("--check", action="store_true")
    run(p.parse_args())
