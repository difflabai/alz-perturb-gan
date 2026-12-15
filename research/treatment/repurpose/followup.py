"""Exploratory checks against another representation, cohort or cell assay."""

import argparse
import json
import sys
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd

from measurements import HERE, assay, opposition

STUDY = HERE.parent
ROOT = STUDY.parents[1]


def read(path):
    return pd.read_csv(path, float_precision="round_trip")


def profiles(reach, bridge, study, keys):
    with np.load(bridge / "reach-expression.npz", allow_pickle=False) as a:
        values, genes, ids = a["values"], a["genes"], a["ids"]
    expected = json.loads((reach / "hash.json").read_text())
    if (
        sha256(np.ascontiguousarray(values, dtype="<f4").tobytes()).hexdigest()
        != expected["digest"]
        or not np.isfinite(values).all()
        or len(ids) != expected["rows"]
    ):
        raise ValueError("Changed RNA matrix")
    m = read(reach / "signatures.csv.gz")
    np.testing.assert_array_equal(m.sig_id, ids)
    m = m[m.study.eq(study) & m.key.isin(keys)].copy()
    if not m.sig_id.is_unique or not m.in_matrix.all():
        raise ValueError("Missing records")
    frame = pd.DataFrame(values.astype(float), index=ids, columns=genes).loc[m.sig_id]
    return m, frame


def axes(study, source, genes):
    recon = pd.read_csv(
        STUDY / "current_v17/recon_vectors.csv.gz",
        index_col="gene",
        keep_default_na=False,
        float_precision="round_trip",
    )
    contrasts = {}
    for arm in ["direct", "separate"]:
        v = recon.filter(regex="-" + arm + "$")
        if v.shape[1] != (4 if study == "copd" else 3):
            raise ValueError("Donor folds")
        contrasts[arm] = v.mean(axis=1).reindex(genes)
    if study == "copd":
        sys.path.insert(0, str(STUDY / "cessation"))
        from patient import groups

        for name, status, ctrl, cases in groups(source):
            if name == "quitting" or name.endswith("_rank"):
                continue
            k = name + "_" + status
            contrasts[k] = (cases.mean(0) - ctrl.mean(0)).reindex(genes)
            print(k, len(ctrl), len(cases), flush=True)
        if len(contrasts) != 8:
            raise ValueError("Expected six smoking-stratified comparisons")
    elif study == "osteo":
        sys.path.insert(0, str(ROOT / "scripts"))
        import cohorts

        cohorts.DATA = source
        x, info = cohorts.external_osteoclast()
        cases = info["cell type"].eq("OC-like cells")
        if not x.index.equals(info.index) or (len(cases), int(cases.sum())) != (16, 8):
            raise ValueError("Different OC data")
        contrasts["external"] = (x[cases].mean(0) - x[~cases].mean(0)).reindex(genes)
    contrasts = pd.DataFrame(contrasts, index=genes)
    ref = read(STUDY / "mechanisms/direction.csv").set_index("gene")
    np.testing.assert_allclose(
        contrasts.direct, ref.direct, rtol=1e-9, atol=1e-11, equal_nan=True
    )
    return contrasts


def neuron_assay(t):
    from rdkit import Chem, rdBase

    path = ROOT / "paper_watch/drug_screen/amyloid_model"
    v = read(path / "held_out.csv")
    flags = set(read(path / "revised_assay_identities.csv").screen_name)
    possible = v.assay_names.map(lambda s: bool(flags.intersection(s.split(" | "))))
    v = v.loc[~possible].copy()
    with rdBase.BlockLogs():
        v["inchikey"] = v.parent.map(
            lambda s: Chem.MolToInchiKey(Chem.MolFromSmiles(s))
        )
    v = v[~v.inchikey.duplicated(False) & v.inchikey.ne("")]
    joint = (v.ab42 <= 0.8) & (v.ratio <= 1) & (v.survival >= 0.9)
    if not joint.equals(v.joint):
        raise ValueError("Changed amyloid criterion")
    return t.merge(
        v[
            [
                "inchikey",
                "assay_names",
                "n_source_rows",
                "ab42",
                "ratio",
                "survival",
                "joint",
            ]
        ],
        how="left",
        on="inchikey",
        validate="1:1",
    )


def compare(t, m, frame, directions, cut):
    external = list(directions)[2:]
    for label, group in [
        ("main", m.pert_dose.eq(10)),
        ("lower", m.pert_dose.between(1, 1.2)),
    ]:
        y = assay(m[group], frame, t.key)
        for name, d in directions.items():
            t[label + "_" + name] = opposition(y, d.to_numpy())
        expected = t.target if label == "main" else t.lower
        np.testing.assert_allclose(
            t[label + "_direct"], expected, atol=1e-9, equal_nan=True
        )
        if len(external) == 6:
            comp = t[[label + "_" + name for name in external]]
            median = comp.median(axis=1, skipna=False)
            positive = comp.gt(0).sum(axis=1).where(median.notna())
            t[label + "_median"] = median
            t[label + "_positive"] = positive
            t[label + "_consistent"] = ((positive >= 5) & (median > 0.05)).where(
                median.notna()
            )
    t["both_generated"] = (
        t[["main_separate", "lower_separate"]].min(axis=1, skipna=False) > cut
    ).where(t.lower.notna())
    if "external" in external:
        t["both_external"] = (
            t[["main_external", "lower_external"]].min(axis=1, skipna=False) > 0.05
        ).where(t.lower.notna())
    if not external:
        t = neuron_assay(t)
    return t


def pairs(t, m, frame, directions, cut):
    m = m.copy()
    m["series"] = m.sig_id.str.split("_", n=1).str[0]
    m["score"] = opposition(frame.to_numpy(), directions.direct.to_numpy())
    m["passed"] = m.score.gt(cut)
    m["main"] = m.pert_dose.eq(10)
    m["lower"] = m.pert_dose.between(1, 1.2)
    keys = ["key", "series", "pert_id"]
    levels = keys + ["pert_dose"]
    a = m[levels].drop_duplicates().sort_values(levels)
    b = m.merge(a.reset_index(drop=True).reset_index(), on=levels, validate="m:1")
    joined = frame.loc[b.sig_id].set_axis(b["index"], axis=0).groupby(level=0).mean()
    a["rna"] = opposition(joined.to_numpy(), directions.direct.to_numpy())
    a["pg"] = opposition(joined.to_numpy(), directions.separate.to_numpy())
    a["signatures"] = b.groupby("index").size().to_numpy()
    a["high_quality"] = b.groupby("index").is_hiq.sum().to_numpy()
    growth = read(HERE / "concentrations.csv")
    a = a.merge(
        growth[["key", "pert_dose", "growth", "panel", "A549", "anchor", "unbound"]],
        on=["key", "pert_dose"],
        validate="m:1",
        how="left",
    )
    if a.growth.isna().any() or not np.isfinite(a.rna).all():
        raise ValueError("Dose information")
    a = a.sort_values(levels)
    for col in ("pert_dose", "rna", "growth", "anchor", "pg", "high_quality"):
        a["previous_" + col] = a.groupby(keys)[col].shift()
    a["eligible"] = (a.pert_dose / a.previous_pert_dose).between(2, 4)
    a["both_rna"] = a.eligible & a.rna.gt(cut) & a.previous_rna.gt(cut)
    a["both_growth"] = a.growth.eq("clear") & a.previous_growth.eq("clear")
    a["passed"] = a.both_rna & a.both_growth
    a["within_peak"] = a.pert_dose.le(a.unbound).where(a.unbound.notna())
    a["both_pg"] = a.pg.gt(cut) & a.previous_pg.gt(cut)
    for col in ("eligible", "both_rna", "passed"):
        t[col + "_pairs"] = t.key.map(a.groupby("key")[col].sum())
    for label in ("main", "lower"):
        t[label + "_individual_passes"] = t.key.map(
            m[m[label]].groupby("key").passed.sum()
        )
    a = a.merge(t[["key", "name"]], on="key", validate="m:1")
    return t, a, m


def run(args):
    trial = json.loads((HERE / "freeze.json").read_text())
    study = trial["study"]
    cut = trial["cutoff"]
    panel = read(HERE / "assays.csv")
    t = panel[panel.role == "listed"].reset_index(drop=True)
    m, frame = profiles(args.reach, args.bridge, study, t.key)
    d = axes(study, args.source, frame.columns)
    first = set(t.columns)
    t = compare(t, m, frame, d, cut)
    t, a, signatures = pairs(t, m, frame, d, cut)
    columns = [
        "key",
        "name",
        "pg_rank",
        "repeat_rank",
        "target_call",
        "two_doses",
        "target_n",
        "lower_n",
    ]
    result = t[columns + [k for k in t if k not in first]]
    print("listed", len(t), "genes", d.notna().sum().to_dict())
    print("eligible pairs", int(a.eligible.sum()), "passing", int(a.passed.sum()))
    print(
        "molecules",
        int(t.passed_pairs.gt(0).sum()),
        "within peak",
        int(a.loc[a.passed, "within_peak"].eq(True).sum()),
    )
    for k, b in [
        ("views", result),
        ("series", a),
        ("signatures", signatures),
        ("contrasts", d.rename_axis("gene").reset_index()),
    ]:
        b.to_csv(
            HERE / (k + ".csv.gz"),
            compression={"method": "gzip", "mtime": 0},
            index=False,
            float_format="%.17g",
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "bridge", "reach"):
        parser.add_argument(name, type=Path)
    run(parser.parse_args())
