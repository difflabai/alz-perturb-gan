"""Construct a Sanger study roster without signals, or unmask after lists are frozen."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from assemble import join, output, read, verify

FILES = {
    "GDSC1_public_raw_data_27Oct23.zip": "04e11c615a73589da74cc8ecb4bcf65ea24587f2f704c4c01ab57381256b30d7",
    "GDSC2_public_raw_data_27Oct23.zip": "45dca6c707dcb8b80e73764adc91aeabe9c620af4a3f1f87648c80c35cd74d1b",
    "screened_compounds_rel_8.5_inchi.csv": "16fb779bf55a0171ef388d1764d074db28c12e3e28ddc74516816dfd2568061d",
}
CELL = ["SANGER_MODEL_ID", "CELL_LINE_NAME"]
RUN = ["series", "ASSAY", "DURATION", "control", "DRUG_ID"]
GROUP = RUN + ["CONC"]
COLUMNS = [
    "BARCODE",
    "SCAN_ID",
    "POSITION",
    "TAG",
    "DRUG_ID",
    "CONC",
    "CELL_LINE_NAME",
    "SANGER_MODEL_ID",
    "ASSAY",
    "DURATION",
]


def materials(folder):
    annotation = pd.read_csv(
        folder / "screened_compounds_rel_8.5_inchi.csv", keep_default_na=False
    )
    universe = pd.read_csv("families.csv", keep_default_na=False)
    eligible = universe[universe.role.isin(["listed", "no features"])]
    v = annotation.merge(
        eligible, left_on="INCHI_KEY", right_on="inchikey", validate="m:1"
    )
    v["identity"] = np.select(
        [v.CHEMBL_ID.eq(v.key), v.CHEMBL_ID.eq("")],
        ["exact", "no ID"],
        default="different ID",
    )
    assert v.DRUG_ID.is_unique
    cols = [
        "key",
        "name",
        "family",
        "role",
        "sites",
        "DRUG_ID",
        "DRUG_NAME",
        "CHEMBL_ID",
        "INCHI_KEY",
        "identity",
    ]
    return v[cols].sort_values("DRUG_ID", ignore_index=True)


def library(folder, series, treatment_ids, open_labels):
    import zipfile

    name = f"GDSC{series}_public_raw_data_27Oct23"
    cols = COLUMNS + ["INTENSITY"] if open_labels else COLUMNS
    data = []
    n = 0
    scans = {}
    with (
        zipfile.ZipFile(folder / (name + ".zip")) as z,
        z.open(name + "/" + name + ".csv") as f,
    ):
        for b in pd.read_csv(
            f,
            usecols=cols,
            chunksize=300000,
            keep_default_na=False,
            na_values={
                k: ["", "NA"] for k in ("DRUG_ID", "CONC", "INTENSITY") if k in cols
            },
            dtype={
                k: str
                for k in [
                    "BARCODE",
                    "CELL_LINE_NAME",
                    "SANGER_MODEL_ID",
                    "DURATION",
                    "ASSAY",
                    "TAG",
                ]
            },
            float_precision="round_trip",
        ):
            n += len(b)
            # Preserve every non-auxiliary position for ambiguity checks, including split chunks.
            keep = b.loc[~b.TAG.eq("DMSO")].copy()
            ctx = keep[
                ["SCAN_ID", "BARCODE", *CELL, "ASSAY", "DURATION"]
            ].drop_duplicates()
            for sig, *record in ctx.itertuples(index=False, name=None):
                if scans.setdefault(sig, record) != record:
                    raise ValueError(f"Changed context {sig}")
            keep = keep.drop(columns=["BARCODE", *CELL, "ASSAY", "DURATION"])
            keep["TAG"] = keep.TAG.astype("category")
            data.append(keep)
    if n != {1: 5976183, 2: 15069449}[series]:
        raise ValueError("Changed well count")
    context = (
        pd.DataFrame.from_dict(
            scans, orient="index", columns=["BARCODE", *CELL, "ASSAY", "DURATION"]
        )
        .rename_axis("SCAN_ID")
        .reset_index()
    )
    if not context.BARCODE.is_unique or not context.SCAN_ID.is_unique:
        raise ValueError("Plate identity")
    wells = pd.concat(data, ignore_index=True)
    del data
    multi = wells.duplicated(["SCAN_ID", "POSITION"], keep=False)
    tr = wells.DRUG_ID.isin(treatment_ids) & wells.TAG.str.fullmatch(r"L\d+-D\d+-S")
    med = wells.TAG.eq("B") & wells.DRUG_ID.isna() & wells.CONC.isna()
    sol = (
        wells.TAG.eq("NC-1")
        & (wells.DRUG_ID.isna() | wells.DRUG_ID.eq(4000))
        & wells.CONC.isna()
    )
    un = wells.TAG.eq("NC-0") & wells.DRUG_ID.isna() & wells.CONC.isna()
    print(
        "Series",
        series,
        "wells",
        n,
        "plates",
        len(scans),
        "linked",
        tr.sum(),
        "ambiguous",
        (tr & multi).sum(),
        "controls",
        sol.sum(),
        un.sum(),
        med.sum(),
        flush=True,
    )
    current = wells.loc[tr & ~multi].copy()
    if not current.CONC.gt(0).all():
        raise ValueError("Invalid concentration")
    current.DRUG_ID = current.DRUG_ID.astype(int)
    current = current.merge(context, on="SCAN_ID", validate="m:1")
    if not open_labels:
        current["INTENSITY"] = 1.0
    if not current.SANGER_MODEL_ID.str.startswith("SIDM").all():
        other = current[~current.SANGER_MODEL_ID.str.startswith("SIDM")]
        print("Unknown model rows omitted", len(other))
        current = current[current.SANGER_MODEL_ID.str.startswith("SIDM")].copy()
    if current.groupby("SANGER_MODEL_ID").CELL_LINE_NAME.nunique().gt(1).any():
        raise ValueError("Repeated model alias")

    def controls(selected, tag):
        q = wells.loc[selected & ~multi]
        if not open_labels:
            q = q.assign(INTENSITY=1.0)
        return (
            q.groupby("SCAN_ID")
            .INTENSITY.agg(**{tag: "median", "n_" + tag: "count"})
            .reset_index()
        )

    blanks = controls(med, "blank")
    plates = []
    current = (
        current.drop(columns=["POSITION", "TAG"])
        .groupby(
            ["SCAN_ID", "BARCODE", *CELL, "DRUG_ID", "CONC", "ASSAY", "DURATION"],
            as_index=False,
        )
        .agg(signal=("INTENSITY", "median"), wells=("INTENSITY", "count"))
    )
    for label, flag in [("NC-1", sol), ("NC-0", un)]:
        comparison = controls(flag, "base")
        if not len(comparison):
            continue
        frame = current.merge(comparison, on="SCAN_ID", validate="m:1").merge(
            blanks, on="SCAN_ID", validate="m:1"
        )
        f = frame[frame.n_blank.ge(3) & frame.n_base.ge(6) & frame.wells.gt(0)].copy()
        if not len(f):
            continue
        f["control"] = label
        f["series"] = series
        if open_labels:
            f = f[f.base.gt(f.blank)].copy()
            f["pct"] = 100 * (f.signal - f.blank) / (f.base - f.blank)
            f["raw"] = 100 * f.signal / f.base.replace(0, np.nan)
            if not np.isfinite(f.pct).all():
                raise ValueError("Nonfinite response")
        else:
            f["pct"] = f["raw"] = 0.0
        plates.append(f)
    return pd.concat(plates, ignore_index=True)


def summary(plates, meta):
    a = plates.groupby([*GROUP, *CELL], as_index=False).agg(
        pct=("pct", "median"),
        plates=("SCAN_ID", "nunique"),
        wells=("wells", "sum"),
        raw=("raw", "median"),
    )
    if a.duplicated([*GROUP, "SANGER_MODEL_ID"]).any():
        raise ValueError("Model counted twice")
    q = a.groupby(GROUP).agg(
        n=("pct", "count"),
        plates=("plates", "sum"),
        wells=("wells", "sum"),
        ptc=("pct", "median"),
        raw=("raw", "median"),
        below=("pct", lambda v: v.lt(80).sum()),
    )
    for line, model in [("A549", "SIDM00903"), ("THP1", "SIDM01172")]:
        t = a[a.SANGER_MODEL_ID.eq(model)].copy()
        if set(t.CELL_LINE_NAME.str.upper().str.replace("-", "", regex=False)) != {
            line
        }:
            raise ValueError("Line changed")
        q = q.join(
            t.set_index(GROUP)[["pct", "plates"]].rename(
                columns={"pct": line, "plates": line + "_plates"}
            )
        )
    q = (
        q.reset_index()
        .merge(meta, on="DRUG_ID", validate="m:1")
        .rename(columns={"CONC": "level"})
    )
    q["source"] = (
        "GDSC"
        + q.series.astype(str)
        + "-"
        + q.ASSAY
        + "-"
        + q.DURATION
        + "-"
        + q.control
        + "-"
        + q.DRUG_ID.astype(str)
    )
    return q.sort_values(["key", "source", "level"]), a


def compute(root, check, open_labels):
    if open_labels:
        from locked import verify_freeze

        verify_freeze()
    verify(root, FILES)
    meta = materials(root)
    output("sanger_material.csv", meta, check or open_labels)
    w = pd.concat(
        [library(root, i, set(meta.DRUG_ID), open_labels) for i in (1, 2)],
        ignore_index=True,
    )
    summary_data, _ = summary(w, meta)
    if open_labels:
        output("sanger_results.csv.gz", summary_data, check)
        lung_bone = w[w.SANGER_MODEL_ID.isin(["SIDM00903", "SIDM01172"])]
        output(
            "sanger_lines.csv.gz",
            lung_bone.sort_values(["series", "SCAN_ID", "DRUG_ID", "CONC", "control"]),
            check,
        )
        return
    layout = summary_data.drop(columns=["ptc", "A549", "THP1", "below", "raw"])
    output("sanger_layout.csv.gz", layout, check)
    growth = read(Path("prism_features.csv.gz"))
    use = layout[
        layout.n.ge(100) & layout.role.eq("listed") & layout.identity.eq("exact")
    ]
    cases = join(use, growth).sort_values(["key", "source", "level", "prism_level"])
    panel = cases[(cases.series == 2) & cases.control.eq("NC-1")]
    print(
        layout.groupby(["series", "ASSAY", "DURATION", "control"])
        .key.agg(["nunique", "size"])
        .to_string()
    )
    print("External planned", len(panel), panel.key.nunique(), panel.family.nunique())
    out = panel[
        ["key", "name", "family", "role", "sites", "source", "level", "prism_level"]
    ]
    output("sanger.csv", out, check)
    if not len(out):
        raise ValueError("Empty Sanger test")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--outcomes", action="store_true")
    args = parser.parse_args()
    compute(args.root, args.check, args.outcomes)
