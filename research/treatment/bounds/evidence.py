"""Retrieve exposure records independently of the expression values and growth tests."""

import argparse
import hashlib
import os
import re
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem.Descriptors import MolWt

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
LUNG, BONE, NEURON = (
    Path(os.environ[k]) / "research/treatment" for k in ["LUNG", "BONE", "NEURON"]
)
sys.path.insert(0, str(NEURON / "plasma"))

# isort: off
from evaluate import outcomes
# isort: on

DIGESTS = {
    "00000000.parquet": "be65749aa1dbcc68d0930f8ac18126cec5c2bc2c0f232f11e8530dad4ba0585c",
    "oncology.xlsx": "6f340f236cd185e7a03f26211efe5714b5ae565bd28bd2a54229165ac7c9f341",
    "tx0c00294_si_002.zip": "77f7846d9dd335cb8cdd5484129c0e7f7847ea15ac7808f64357853f0434d0b2",
    "G100.pdf": "a85519d8bd0327d480e7efc9216f6031d17acd64f062cc220a0332990b38d1d7",
    "K100.pdf": "905819e0876a65716f460fa938c12f10e09d8651f295260ef010b350a0e77417",
}


def checked(p):
    if hashlib.sha256(p.read_bytes()).hexdigest() != DIGESTS[p.name]:
        raise ValueError(p)
    return p


def recheck(drugs, folder):
    t, _ = outcomes(folder)
    t["shared"] = t.groupby("key").row.transform(
        lambda r: "|".join(map(str, sorted(r)))
    )
    t["parent_count"] = t.groupby("full").row.transform("size")
    t = t.rename(
        columns={"key": "first_block", "name": "source_name", "full": "inchikey"}
    )
    tab = drugs[drugs.source_1 == "ambiguous connectivity"][
        ["key", "name", "inchikey"]
    ].copy()
    tab["first_block"] = tab.inchikey.str[:14]
    q = tab.merge(t, on=["first_block", "inchikey"], how="left", validate="1:m")
    q["accept"] = (
        q.usable.eq(True)
        & q.parent_count.eq(1)
        & q.duplicate.eq(True)
        & ~q.name.isin(["leflunomide", "nabumetone"])
        & ~q.source_name.isin(["leflunomide", "nabumetone"])
    )
    q["peak"] = q.free_uM.where(q.accept)
    q["other_rows"] = q.first_block.map(t.set_index("first_block").shared.to_dict())
    return q[
        [
            "key",
            "name",
            "inchikey",
            "other_rows",
            "row",
            "source_name",
            "parent_count",
            "total_uM",
            "relation",
            "ppb",
            "copied",
            "agrees",
            "accept",
            "peak",
        ]
    ]


def human(drugs, cache):
    records = []
    for study, src in [("copd", LUNG), ("osteo", BONE), ("alz", NEURON)]:
        old = pd.read_csv(src / "extended/enrolled.csv")
        data = pd.read_csv(src / "coverage/human.csv")
        ref = old[old.group.isin(["original", "added"]) & old.name.isin(data.name)]
        x = ref[["key", "name", "inchikey"]].merge(
            drugs[["key", "name", "inchikey"]],
            on=["key", "inchikey", "name"],
            validate="1:1",
        )
        records.append(x.merge(data, on="name", validate="1:m").assign(review=study))
    table = pd.concat(records, ignore_index=True).drop_duplicates(
        subset=["key", "context", "route"]
    )
    table["active"] = table.name != "pralatrexate"
    p = table[table.name == "pralatrexate"]
    if len(p):
        # Direct combined PDX-008 mean for the full PK group, distinct from the subset.
        checked(cache / "G100.pdf")
        checked(cache / "K100.pdf")
        assert len(p) == 1 and p.key.item() == "CHEMBL1201746"
        direct = p.assign(
            active=True,
            context="PDX-008 combined mean, full PK group, sample count unspecified",
            peak_low=6000,
            peak_high=6000,
            peak_units="ng/mL",
            peak_source="https://www.pmda.go.jp/drugs/2017/P20170605001/770098000_22900AMX00585000_G100_1.pdf#page=25",
            binding_source="https://www.pmda.go.jp/drugs/2017/P20170605001/770098000_22900AMX00585000_K100_1.pdf#page=42",
        )
        table = pd.concat([table, direct], ignore_index=True)
    return table


def bounds(v):
    if isinstance(v, (int, float)) and 0 <= v < 1:
        return float(v), float(v)
    m = re.fullmatch(r"(\d+(?:\.\d+)?)-(\d+(?:\.\d+)?)%", str(v))
    if m:
        return float(m[1]) / 100, float(m[2]) / 100
    m = re.fullmatch(r"([<>])(\d+(?:\.\d+)?)%", str(v))
    if m:
        z = float(m[2]) / 100
        return (0, z) if m[1] == "<" else (z, 1)
    return None, None


def oncology(drugs, cache):
    path = checked(Path(os.environ["TARGETS"]) / "drug_molecule/00000000.parquet")
    all_drugs = pd.read_parquet(
        path,
        columns=["id", "parentId", "name", "inchiKey", "tradeNames", "canonicalSmiles"],
    )
    t = pd.read_excel(checked(cache / "oncology.xlsx"), usecols="A:AE")
    names = t["Generic Name"].str.strip().str.lower()
    rows = []
    avoid = {
        "clofarabine": "pediatric series",
        "topotecan": "lactone only",
        "pralatrexate": "different regimen and co-treatment",
        "mitotane": "responders only",
        "valrubicin": "local bladder exposure",
        "dexrazoxane": "combination exposure",
    }
    for i, r in t[names.isin(drugs.name)].iterrows():
        drug = drugs[drugs.name.eq(names[i])]
        if len(drug) != 1:
            raise ValueError("Ambiguous name")
        key = drug.key.item()
        parent = all_drugs[all_drugs.id.eq(key)].iloc[0]
        same = all_drugs[all_drugs.parentId.eq(key) | all_drugs.id.eq(key)]
        brand = r["Brand Name"].strip()
        labels = {
            z["label"].lower() for vs in same.tradeNames if vs is not None for z in vs
        }
        molecule = Chem.MolFromSmiles(parent.canonicalSmiles)
        mw = MolWt(molecule)
        reported = r.iloc[4]
        total = float(r["Cmax (uM)"])
        mass = float(r["Cmax (ng/ml)"])
        low, high = bounds(r["Protein binding"])
        item = {
            "key": key,
            "name": names[i],
            "inchikey": drug.inchikey.item(),
            "row": i + 2,
            "brand": brand,
            "route": r.Route,
            "total_uM": total,
            "ng_ml": mass,
            "mw_reported": reported,
            "mw_calculated": mw,
            "binding_lower": low,
            "binding_upper": high,
            "brand_match": brand.lower() in labels,
        }
        status = avoid.get(names[i], "accept")
        if (
            parent["name"].lower() != names[i]
            or not item["brand_match"]
            or not parent.inchiKey
            == drug.inchikey.item()
            == Chem.MolToInchiKey(molecule)
        ):
            status = "identity"
        elif abs(reported - mw) > 0.1:
            status = "mass mismatch"
        elif total <= 0 or not np.isclose(total * reported, mass, rtol=0.01, atol=0):
            status = "unit mismatch"
        elif low is None:
            status = "binding unavailable"
        item["status"] = status
        rows.append(item)
    return pd.DataFrame(rows)


def pooled(drugs, cache):
    with (
        zipfile.ZipFile(checked(cache / "tx0c00294_si_002.zip")) as z,
        z.open(
            "supplementary_ChemResTox/DataFile_07_total_plasma_concentrations_approved_drugs_with_refs.txt"
        ) as f,
    ):
        s = pd.read_csv(f, sep="\t")
    assert set(s.type) == {"Cmax", "Normal/therapeutic blood-plasma concentration"}
    counts = s.groupby(["parent_chembl_id", "type"]).size().unstack(fill_value=0)
    return (
        drugs[["key", "name"]]
        .join(counts, on="key", how="inner")
        .rename(
            columns={
                "Normal/therapeutic blood-plasma concentration": "ordinary",
                "Cmax": "peaks",
            }
        )
    )


def create(cache, folder):
    x = pd.read_csv(ROOT / "extended/enrolled.csv")
    drugs = x[x.group.isin(["original", "added"]) & x.peak.isna()].copy()
    return {
        "identity.csv": recheck(drugs, folder),
        "clinical.csv": human(drugs, cache),
        "products.csv": oncology(drugs, cache),
        "pooled.csv": pooled(drugs, cache),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("binding", type=Path)
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    for name, data in create(a.cache, a.binding).items():
        b = data.to_csv(index=False, float_format="%.17g").encode()
        if a.check:
            if b != (HERE / name).read_bytes():
                raise ValueError(name)
        else:
            (HERE / name).write_bytes(b)
        print(name, len(data))
