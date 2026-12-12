"""Join only published research codes and check them against both study releases."""

import argparse
import csv
import gzip
import hashlib
import re
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
PUBLIC = "https://pmc-oa-opendata.s3.amazonaws.com/"
GEO = "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE263nnn/GSE263034/"
TABLE = "PMC12092304.2.xml"
OLD = "PMC6598630.1.xml"
SHEET = "41591_2025_3574_MOESM2_ESM.xlsx"
PLATFORMS = [
    "GSE263034-GPL24676_series_matrix.txt.gz",
    "GSE263034-GPL34284_series_matrix.txt.gz",
]
ARCHIVE = "GSE263034_RAW.tar"
FILES = {
    TABLE: (
        PUBLIC + "PMC12092304.2/" + TABLE,
        "5ade6c4f7c70d619d3ed946dacd3593cb204890161c5dff22800f02c71609602",
    ),
    OLD: (
        PUBLIC + "PMC6598630.1/" + OLD,
        "86a077be68629e9f3f14f4fce2be31d45f86c10550c4030015d0b9800702c44d",
    ),
    SHEET: (
        PUBLIC + "PMC12092304.1/" + SHEET,
        "14f8c688d04505ae906fd3581ecb8e8c6a5ea3efde66c54f8e2575f1a77f7e79",
    ),
    PLATFORMS[0]: (
        GEO + "matrix/" + PLATFORMS[0],
        "acd738aa231a2c1ee862edee922e02c874d000b72a6396279c627fdb825073dc",
    ),
    PLATFORMS[1]: (
        GEO + "matrix/" + PLATFORMS[1],
        "19198b158e1ed4e3cd72a1152d3c3be85854b5ad61f331c8e20bac04b997fc51",
    ),
    "GSE263034.filelist": (
        GEO + "suppl/filelist.txt",
        "cdc605fd19c34be6ba0d115be0400377214523707f5e9db7e2a279cf81bc91bd",
    ),
    ARCHIVE: (
        GEO + "suppl/" + ARCHIVE,
        "b11b7f25367c593bb9c7b246c2243eba2a15ba06fd2b4bc2a99b3557fe37ce42",
    ),
}
NND = "NND"
NON = "nAD"
LOW = "iAD-lim (AN1792)"
HIGH = "iAD-ext (AN1792)"
GROUPS = [NND, NON, LOW, HIGH]
COUNT = [6, 6, 6, 7]
TITLE = {
    NND: ("NND", "Non-Neurological Disease (NND)"),
    NON: ("nAD", "Non-Immunized AD (nAD)"),
    LOW: ("AN1792", "AN1792 Immunized AD (iAD)"),
    HIGH: ("AN1792", "AN1792 Immunized AD (iAD)"),
}
# Explicit versions of the aliases printed in the two source tables.
SUFFIX = {
    "A34583.2": "A34583",
    "A34933.2": "A34933",
    "A34291A": "A34291",
    "A34992A": "A34992",
}


def save(name, frame, write):
    path = HERE / name
    v = frame.to_csv(index=False, lineterminator="\n", float_format="%.17g")
    if write:
        path.write_text(v)
    elif v != path.read_text():
        raise ValueError("Mismatch: " + name)


def verify(root, fetch=False, metadata_only=False):
    if HERE in root.resolve().parents or root.resolve() == HERE:
        raise ValueError("Use local storage for data")
    for name, (url, expected) in FILES.items():
        if name == ARCHIVE and metadata_only:
            continue
        p = root / name
        if fetch and not p.exists():
            root.mkdir(exist_ok=True, parents=True)
            tmp = p.with_suffix(p.suffix + ".part")
            with urllib.request.urlopen(url, timeout=300) as f, tmp.open("wb") as out:
                while piece := f.read(1024**2):
                    out.write(piece)
            tmp.replace(p)
        with p.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != expected:
                raise ValueError("Check release for " + name)


def ids(source):
    ref = source.removeprefix("AN1792.").replace("-", ".")
    return SUFFIX.get(ref, ref)


def clinical(root, filename, table, n, k):
    node = ET.parse(root / filename).find('.//table-wrap[@id="' + table + '"]')
    t = {}
    for row in node.findall(".//tr"):
        values = ["".join(c.itertext()).strip() for c in row.findall("td")]
        if len(values) > 1:
            if len(values) != k or values[0] in t:
                raise ValueError("Invalid case table")
            t[values[0]] = values
    if len(t) != n:
        raise ValueError("Table shape")
    return t


def sources(root):
    out = {}
    for f in PLATFORMS:
        with gzip.open(root / f, "rt") as h:
            records = list(csv.reader(h, delimiter="\t"))

        def field(label, start="", records=records):
            (row,) = [
                r[1:]
                for r in records
                if r and r[0] == "!Sample_" + label and r[1].startswith(start)
            ]
            return row

        for gsm, title, tissue, arm in zip(
            field("geo_accession"),
            field("title"),
            field("source_name_ch1"),
            field("characteristics_ch1", "treatment:"),
            strict=True,
        ):
            if gsm in out or tissue != "Frontal Cortex":
                raise ValueError("Overlapping specimens or tissue")
            out[gsm] = (
                title,
                arm.removeprefix("treatment: "),
                f.split("-")[1].split("_")[0],
            )
    return out


def normalize(value):
    s = value.strip().casefold()
    if s in ["na", "n/k", "n/a", "?", "--"]:
        return None
    if s in ["-", "–", "−", "—"]:
        return "-"
    try:
        return float(s)
    except ValueError:
        return s


def match(root):
    clinical_table = clinical(root, TABLE, "T1", 25, 19)
    before = clinical(root, OLD, "awz142-T1", 22, 10)
    pathology = clinical(root, OLD, "awz142-T2", 22, 9)
    samples = sources(root)
    layers = pd.read_excel(
        root / SHEET, sheet_name="AN1792_manual_layers", header=2, usecols=["sample_id"]
    )
    names = set(layers.sample_id.dropna().astype(str))
    filelist = pd.read_csv(root / "GSE263034.filelist", sep="\t")
    labels = [
        n.removesuffix("_matrix.mtx.gz")
        for n in filelist.Name
        if n.endswith("_matrix.mtx.gz")
    ]
    sheet = [ids(n) for n in names]
    if (
        len(set(sheet)) != len(names)
        or set(sheet) != set(clinical_table)
        or len(labels) != 25
        or len(samples) != 25
    ):
        raise ValueError("Clinical keys differ")
    details = []
    audit = []
    for label in sorted(labels):
        gsm, tag = label.split("_")
        case = ids(tag)
        raw = tag.replace("-", ".")
        if raw.startswith("102."):
            raw = "AN1792." + raw
        if raw not in names:
            raise ValueError("No matching source code")
        r = clinical_table[case]
        group = r[2]
        title, treatment, platform = samples[gsm]
        prefix, condition = TITLE[group]
        if (
            not re.fullmatch(re.escape(prefix) + r"-[0-9]+", title)
            or treatment != condition
            or r[1] != "FCX"
        ):
            raise ValueError("Treatment or region mismatch")
        record = {
            "label": label,
            "gsm": gsm,
            "case": case,
            "group": group,
            "platform": platform,
            "age": float(r[6]),
            "female": float(r[7] == "f"),
        }
        if group in (LOW, HIGH):
            key = case.removeprefix("102.")
            if title != "AN1792-" + key or pathology[key][2] != "Immunized":
                raise ValueError("Unclear immunized case")
            age, prior = before[key], pathology[key]
            record.update(
                dose=float(r[11]),
                injections=float(r[12])
                if normalize(r[12]) is not None
                else float("nan"),
                titre=float(r[13]),
                survival=float(r[18]),
                plaque=float(r[15]),
                stage=r[17],
                earlier_titre=normalize(age[3]),
                earlier_plaque=normalize(prior[5]),
            )
            for feature, i, v in [
                ("dose", 11, age[1]),
                ("injections", 12, age[2]),
                ("titre", 13, age[3]),
                ("months", 18, age[4]),
                ("dementia_years", 16, age[5]),
                ("last_status", 17, age[6]),
                ("age", 6, age[7]),
                ("APOE4", 9, age[9]),
                ("removal", 14, prior[4]),
                ("plaque", 15, prior[5]),
            ]:
                left, right = normalize(r[i]), normalize(v)
                known = left is not None and right is not None
                audit.append(
                    {
                        "field": feature,
                        "new_known": int(left is not None),
                        "old_known": int(right is not None),
                        "comparable": int(known),
                        "agree": int(known and left == right),
                        "different": int(known and left != right),
                    }
                )
        details.append(record)
    t = pd.DataFrame(details).set_index("label", verify_integrity=True)
    if (
        not t.case.is_unique
        or set(t.gsm) != set(samples)
        or not t.gsm.is_unique
        or t.group.value_counts().loc[GROUPS].tolist() != COUNT
        or not t.age.between(40, 105).all()
    ):
        raise ValueError("Invalid study sample")
    return t, pd.DataFrame(audit).groupby("field", as_index=False).sum()


def summary(t):
    results = []
    for group in GROUPS:
        d = t[t.group == group]
        r = {
            "group": group,
            "people": len(d),
            "platform_24676": int(d.platform.eq("GPL24676").sum()),
            "female": int(d.female.sum()),
            "age_median": d.age.median(),
        }
        if group in (LOW, HIGH):
            r.update(
                dose_50_ug=int(d.dose.eq(50).sum()),
                dose_225_ug=int(d.dose.eq(225).sum()),
                injections_known=int(d.injections.notna().sum()),
                min_injections=d.injections.min(),
                max_injections=d.injections.max(),
                severe=int(d.stage.eq("Severe").sum()),
                moderate=int(d.stage.eq("Moderate").sum()),
                plaque_median=d.plaque.median(),
                titre_median=d.titre.median(),
                months_median=d.survival.median(),
            )
        results.append(r)
    return pd.DataFrame(results)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--fetch", action="store_true")
    p.add_argument("--metadata-only", action="store_true")
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    verify(a.root, a.fetch, a.metadata_only)
    data, audit = match(a.root)
    for name, frame in [("clinical.csv", summary(data)), ("agreement.csv", audit)]:
        print(frame.to_string(index=False))
        save(name, frame, a.write)
