"""Freeze identities, usable exposure pairs and existing ranks without reading RNA outcomes."""

import argparse
import csv
import gzip
import hashlib
import re
from collections import defaultdict
from pathlib import Path

import pandas as pd
from rdkit import Chem

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
FILES = {
    "hms.sdf": "07d0f372f351425b90c0d264e4b68e05cb57d8ec75d6c5beba4d77d2a3b3a33e",
    "matrix.gz": "5339ecc270069006b3cede747ee646b707852ecb2c6e5fe2d6c474d4db9ca3d1",
    "source4.xlsx": "e59c4291e9fcd4b2cdb144e7b001823533a6b8d2c009059df735fbbe80376c14",
}
INPUTS = [
    "../levels/genes.csv",
    "../repurpose/contrasts.csv.gz",
    "../repurpose/rankings.csv",
    "../repurpose/assays.csv",
    "../extended/enrolled.csv",
    "decisions_at_enrollment.csv",
    "../../../docs/estimates.csv",
]
OUTPUTS = ["reagents.csv", "plates.csv", "exposure.csv", "predictions.csv"]


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def check_inputs():
    for row in (HERE / "SHA256SUMS").read_text().splitlines():
        checksum, name = row.split("  ")
        if digest(HERE / name) != checksum:
            raise ValueError("Frozen input changed: " + name)


def save(name, df, check):
    path = HERE / name
    data = df.to_csv(index=False, lineterminator="\n", float_format="%.17g").encode()
    if check:
        if path.read_bytes() != data:
            raise ValueError("Mismatch " + name)
    else:
        path.write_bytes(data)


def select_pair(levels, limit):
    eligible = sorted({v for v in levels if 0 < v <= limit}, reverse=True)
    if not eligible:
        return None, None
    return eligible[0], next((v for v in eligible if v <= eligible[0] / 2), None)


def metadata(file):
    with gzip.open(file, "rt", encoding="utf8") as f:
        fields = [
            r
            for r in csv.reader(f, delimiter="\t")
            if r and r[0].startswith("!Sample_")
        ]
    attr = {
        r[1].split(": ")[0]: [v.partition(": ")[2] for v in r[1:]]
        for r in fields
        if r[0] == "!Sample_characteristics_ch1" and r[1]
    }
    samples = pd.DataFrame(attr)
    if len(samples) != 764 or not samples.cell_line.eq("ReNcell VM").all():
        raise ValueError("Unexpected GEO panel")
    for field, col in [("title", "well"), ("geo_accession", "gsm")]:
        samples[col] = [
            v.split()[0]
            for v in next(r[1:] for r in fields if r[0] == "!Sample_" + field)
        ]
        if samples[col].nunique() != len(samples):
            raise ValueError("Duplicate well or ID")
    if not samples.well.str.fullmatch(r"dge[12]_[A-P][0-2]\d").all():
        raise ValueError("Plate ID")
    samples["plate"] = samples.well.str[:4].str.upper()
    samples["level_uM"] = pd.to_numeric(samples.drug_concentration_um)
    return samples.rename(columns={"drug_treatment": "drug"})[
        ["gsm", "well", "plate", "drug", "level_uM"]
    ]


def structures(path, selected):
    result = defaultdict(set)
    for block in path.read_text(encoding="latin1").split("$$$$"):
        data = dict(re.findall(r"> <(.*?)>\n(.*?)\n", block))
        code = data.get("facility_reagent_id")
        if code not in selected:
            continue
        mol = Chem.MolFromSmiles(data["smiles"])
        if mol is None or Chem.MolToInchiKey(mol) != data["inchi_key"]:
            raise ValueError("SMILES disagreement " + code)
        result[code].add(data["inchi_key"])
    return {k: next(iter(v)) for k, v in result.items() if len(v) == 1}


def join(reagents, molecules):
    if not molecules.inchikey.is_unique or molecules.inchikey.isna().any():
        raise ValueError("Multiple parents")
    return reagents.merge(molecules, on="inchikey", how="left", validate="m:1")


def schedule(drugs, plates):
    decisions = pd.read_csv(HERE / INPUTS[5], float_precision="round_trip").set_index(
        "key"
    )
    alt = pd.read_csv(HERE / INPUTS[6], float_precision="round_trip").set_index("key")
    rows = []
    for r in drugs.itertuples():
        if r.group not in ("original", "added") and r.drug != "metformin":
            continue
        key = r.key
        if r.drug == "metformin":
            if r.id != "HMSL10622" or isinstance(key, str):
                raise ValueError("Revisit missing reagent")
            key = "CHEMBL1431"
        d = decisions.loc[key]
        if d["name"] != r.drug or d.free_peak_min_uM != d.free_peak_max_uM:
            raise ValueError("Check exposure range or label")
        limits = [("blood", d.free_peak_min_uM)]
        if r.drug == "pazopanib":
            if d.free_peak_min_uM != 1.329:
                raise ValueError("Blood baseline changed")
            limits.append(("binding study", 132.9 * 0.0106 / 100))
        if r.drug == "metformin":
            if d.free_peak_min_uM != 7.9 or alt.at[key, "alternative"] != 13.9:
                raise ValueError("Metformin values changed")
            limits += [
                ("other blood", alt.at[key, "alternative"]),
                ("spinal fluid mean", 95.6 / 129.16),
            ]
        values = plates.loc[plates.id.eq(r.id) & plates.plate.eq(r.plate), "level_uM"]
        for label, limit in limits:
            high, low = select_pair(values, limit)
            rows.append(
                {
                    "drug": r.drug,
                    "plate": r.plate,
                    "comparison_key": key,
                    "identity": r.identity,
                    "primary_result": d.result,
                    "source": label,
                    "limit_uM": limit,
                    "high": high,
                    "low": low,
                }
            )
    df = pd.DataFrame(rows)
    if len(df) != 15 or df.low.notna().sum() != 3:
        raise ValueError("Unexpected pair coverage")
    return df


def build(data, check):
    for name, expected in FILES.items():
        if digest(data / name) != expected:
            raise ValueError(name)
    samples = metadata(data / "matrix.gz")
    a = pd.read_excel(
        data / "source4.xlsx", usecols=["Plate", "LINCSID", "Drug"]
    ).rename(columns={"Plate": "plate", "LINCSID": "id", "Drug": "drug"})
    if a.id.nunique() != 80 or len(a) != 85:
        raise ValueError("Reagents")
    keys = structures(data / "hms.sdf", set(a.id))
    a["inchikey"] = a.id.map(keys)
    b = pd.read_csv(
        HERE / INPUTS[4],
        keep_default_na=False,
        usecols=["key", "name", "inchikey", "group"],
    )
    links = join(a, b)
    listed = b[b.group.isin(["original", "added"])].set_index("name")
    links["identity"] = "full key"
    links.loc[links.inchikey.isna(), "identity"] = "no unique HMS structure"
    links.loc[
        links.drug.isin(listed.index) & links.key.isna() & links.inchikey.notna(),
        "identity",
    ] = "different full key"
    links = links.sort_values(["plate", "drug"])
    plates = samples.merge(
        links[["plate", "drug", "id", "key"]],
        on=["plate", "drug"],
        how="left",
        validate="m:1",
    )
    if set(links.id) != set(plates.id.dropna()):
        raise ValueError("Missing plate")
    exp = schedule(links, plates)
    rank = pd.read_csv(HERE / INPUTS[2], float_precision="round_trip")
    measured = pd.read_csv(
        HERE / INPUTS[3], usecols=["key", "target"], float_precision="round_trip"
    ).rename(columns={"target": "Earlier measurement"})
    pred = rank.merge(measured, on="key", validate="1:1")
    pred = pred[pred.key.isin(links.key)].sort_values("key")
    if len(pred) != 14 or sum(pred.role.eq("listed")) != 10:
        raise ValueError("Ranking sample")
    for name, output in zip(OUTPUTS, [links, plates, exp, pred], strict=True):
        save(name, output, check)
    if check:
        check_inputs()
    else:
        paths = ["PLAN.md", "enroll.py", *INPUTS, *OUTPUTS]
        (HERE / "SHA256SUMS").write_text(
            "".join(digest(HERE / p) + "  " + p + "\n" for p in paths)
        )
    print(
        "Metadata only",
        len(plates),
        "wells",
        len(links),
        "reagent-plate pairs",
        len(keys),
        "unique structures",
        len(pred),
        "ranked matches",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("--check", action="store_true")
    opts = p.parse_args()
    build(opts.data, opts.check)
