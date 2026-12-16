"""Lock identities and eligible endpoints from public registries, without activity data."""

import argparse
import csv
import gzip
import hashlib
import io
import os
import re
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZipFile

import openpyxl
from rdkit import Chem, rdBase
from rdkit.Chem.MolStandardize import rdMolStandardize

HERE = Path(__file__).resolve().parent
CACHE = Path(os.environ.get("CACHE", "."))
FILES = {
    "dsstox.zip": "66fc9d4d3bda053ab60ee01e2ff0ed4ba030339588c40711b6939faede6cf4c3",
    "assay_annotations_invitrodb_v4_3_AUG2025.xlsx": "eecbdac47fe4b4c3db765d412d15526331c269d36c7d79dde938f59ea60461f9",
    "analytical_qc_invitrodb_v4_3_AUG2025.xlsx": "7d562347a459da5e03e51bb3f40b1561b9d07f96a0b695bbdc296e19c2e7cd67",
}
SITES = {"copd": "LUNG", "osteo": "BONE", "alz": "NEURON"}
# Complementary checks. Human assays only. No leak/release marker interpreted as a cell count.
EXTRA = {
    "airway": [198, 2845, 2873],
    "immune": [292, 314, 318, 2811, 2929, 2931],
    "neural": [1825, 2703, 2775, 2792, 2794, 2960, 3070, 3167],
    "peripheral": [1826, 2547],
}


def verify(path):
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != FILES[path.name]:
            raise ValueError("input " + path.name)
    return path


def table(pattern):
    x = next(CACHE.glob(pattern + "*xlsx"))
    wb = openpyxl.load_workbook(verify(x), read_only=True, data_only=True)
    try:
        sh = wb.active
        sh.reset_dimensions()
        rows = iter(sh.values)
        hd = next(rows)
        for values in rows:
            yield dict(zip(hd, values, strict=False))
    finally:
        wb.close()


def emit(name, rows, check):
    h = io.StringIO()
    w = csv.DictWriter(h, fieldnames=list(rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    path = HERE / name
    b = h.getvalue().encode()
    if check:
        original = path.read_bytes()
        if (gzip.decompress(original) if name.endswith(".gz") else original) != b:
            raise ValueError(name)
    else:
        path.write_bytes(gzip.compress(b, mtime=0) if name.endswith(".gz") else b)


def products():
    result = {}
    for study, key in SITES.items():
        folder = Path(os.environ[key]) / "research/treatment"
        with (folder / "parent_levels/current.csv").open() as f:
            accepted = {r["key"]: r for r in csv.DictReader(f)}
        with (folder / "extended/enrolled.csv").open() as f:
            eligible = {r["key"]: r for r in csv.DictReader(f) if r["listing"]}
        if eligible.keys() != accepted.keys():
            raise ValueError("cohort")
        for k, r in eligible.items():
            inchikey = r["inchikey"]
            row = result.setdefault(
                inchikey,
                {
                    "key": k,
                    "name": r["name"],
                    "inchikey": inchikey,
                    "studies": [],
                    "held": [],
                },
            )
            if (row["key"], row["name"]) != (k, r["name"]):
                raise ValueError("ambiguous")
            row["held" if accepted[k]["gap"] == "material" else "studies"].append(study)
    return {
        k: {**r, "studies": "|".join(r["studies"]), "held": "|".join(r["held"])}
        for k, r in result.items()
    }


def endpoints():
    sites = {k: group for group, ids in EXTRA.items() for k in ids}
    for r in table("assay_annotations"):
        idx = int(r["aeid"])
        if r["organism"] != "human" or int(r["data_usability"]) != 1:
            continue
        if (
            r["assay_source_name"] == "TOX21"
            and r["normalized_data_type"] == "percent_activity"
            and r["signal_direction"] == "loss"
            and r["cell_viability_assay"] == 1
            and r["timepoint_hr"] == 24
            and "ATP" in str(r["assay_component_desc"])
            and not r["assay_component_endpoint_name"].startswith("TOX21_RT_")
        ):
            group = "common"
        elif idx in sites:
            group = sites[idx]
        else:
            continue
        yield {
            "panel": group,
            "aeid": idx,
            "acid": int(r["acid"]),
            "endpoint": r["assay_component_endpoint_name"],
            "cell": re.sub(r"\s+", " ", r["cell_short_name"].replace("Â", "")).strip(),
            "hours": r["timepoint_hr"],
            "units": r["normalized_data_type"],
            "direction": r["signal_direction"],
            "viability": r["cell_viability_assay"],
        }


def catalog(sql):
    source = {}
    raw = sql.read_text()
    pat = r"\((\d+),'[^']*','(?:[^'\\]|\\.)*','(DTXSID\d+)'\)"
    for cid, dtx in re.findall(pat, raw):
        if dtx in source:
            raise ValueError("duplicate substance")
        source[dtx] = cid
    if len(source) != 10487 or len(set(source.values())) != len(source):
        raise ValueError("chemical table")
    return source


# Only isolated counterions. Require exactly one remaining component, unchanged connectivity
# and the full target key after uncharging. The primary assay used the original material.
SALTS = {
    "Cl",
    "Br",
    "I",
    "[Cl-]",
    "[Br-]",
    "[I-]",
    "[Na+]",
    "[K+]",
    "[Li+]",
    "[Ca+2]",
    "[Mg+2]",
    "[NH4+]",
    "O",
    "OS(=O)(=O)O",
    "O=S(=O)([O-])O",
    "O=S(=O)([O-])[O-]",
    "CS(=O)(=O)O",
    "CS(=O)(=O)[O-]",
    "CC(=O)O",
    "CC(=O)[O-]",
    "OP(=O)(O)O",
    "O=P(O)(O)[O-]",
    "OC(=O)CC(O)(CC(O)=O)C(O)=O",
    "OC(=O)/C=C/C(O)=O",
    "OC(=O)/C=C\\C(O)=O",
    "CC1=CC=C(C=C1)S(O)(=O)=O",
    "O=C(O)[C@H](O)[C@@H](O)C(=O)O",
    "O=C(O)[C@@H](O)[C@H](O)C(=O)O",
}
SMALL = {Chem.MolToSmiles(Chem.MolFromSmiles(x)) for x in SALTS}


def parent(key, smiles, wanted):
    if not key or not smiles or "*" in smiles:
        return "no structure", "", ""
    if key not in wanted and "." not in smiles:
        return "different structure", "", ""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or Chem.MolToInchiKey(mol) != key:
        return "structure mismatch", "", ""
    if key in wanted:
        return "exact", key, ""
    parts = Chem.GetMolFrags(mol, asMols=True)
    if len(parts) < 2:
        return "different structure", "", ""
    other = [x for x in parts if Chem.MolToSmiles(x) not in SMALL]
    if len(other) != 1:
        return "unresolved components", "", ""
    cleaned = rdMolStandardize.Uncharger().uncharge(other[0])
    newkey = Chem.MolToInchiKey(cleaned)
    if newkey not in wanted:
        return "other parent", "", ""
    return (
        "salt or hydrate",
        newkey,
        "|".join(
            sorted(Chem.MolToSmiles(x) for x in parts if Chem.MolToSmiles(x) in SMALL)
        ),
    )


def identities(wanted, source):
    seen = set()
    matches = []
    audit = Counter()
    with (
        ZipFile(verify(CACHE / "dsstox.zip")) as z,
        z.open("DSSTox_CCD_dump_12092025/DSSToxCCDdump.csv") as b,
    ):
        reader = csv.reader(io.TextIOWrapper(b, encoding="utf-8"))
        cols = next(reader)
        for row in reader:
            if not row or row[0] not in source:
                continue
            r = dict(zip(cols, row, strict=True))
            if r["DTXSID"] in seen:
                raise ValueError("duplicate DTXSID")
            seen.add(r["DTXSID"])
            how, key, removed = parent(r["INCHIKEY"], r["SMILES"], wanted)
            audit[how] += 1
            if key:
                matches.append(
                    dict(
                        **wanted[key],
                        chid=source[r["DTXSID"]],
                        dtxsid=r["DTXSID"],
                        match=how,
                        source_name=r["PREFERRED_NAME"],
                        source_key=r["INCHIKEY"],
                        removed=removed,
                        source_smiles=r["SMILES"],
                    )
                )
    if seen != source.keys():
        raise ValueError("missing registry entries")
    return sorted(matches, key=lambda r: (r["key"], r["dtxsid"])), audit


def sample_quality(matched):
    checks = defaultdict(list)
    for r in table("analytical_qc"):
        code = r["dsstox_substance_id"]
        if code not in matched:
            continue
        if r["qc_level"] == "sample" and r["spid"]:
            checks[(code, r["spid"])].append(str(r["pass_or_caution"]))
    return [
        {
            "dtxsid": k,
            "spid": s,
            "qc": "pass" if set(calls) == {"pass"} else "caution",
            "assessments": len(calls),
        }
        for (k, s), calls in sorted(checks.items())
    ]


def run(check):
    if rdBase.rdkitVersion != "2025.09.6":
        raise ValueError(rdBase.rdkitVersion)
    panels = list(endpoints())
    if Counter(x["panel"] for x in panels) != dict(
        common=42, **{k: len(v) for k, v in EXTRA.items()}
    ):
        raise ValueError("panels")
    emit("assays.csv", panels, check)
    desired = products()
    with rdBase.BlockLogs():
        matches, counts = identities(desired, catalog(CACHE / "chemical.sql"))
    print(
        "Registry",
        counts,
        "products",
        len(desired),
        "mapped",
        len({x["key"] for x in matches}),
    )
    emit("matched.csv", matches, check)
    emit(
        "registry_totals.csv",
        [{"reason": k, "substances": v} for k, v in sorted(counts.items())],
        check,
    )
    emit("quality.csv.gz", sample_quality({r["dtxsid"] for r in matches}), check)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    run(not ap.parse_args().write)
