"""Pin identities, nominal levels and chemistry groups before scoring outcomes."""

import argparse
import gzip
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
ROUND = ROOT.parent / "rounds/2026-12-17-wider-tests"
D = json.loads((ROOT / "repurpose/freeze.json").read_text())["study"]
N, ANCHOR = {"copd": (691, 5.0), "osteo": (151, 3.0), "alz": (1516, 5.0)}[D]
CODE = Path(os.environ.get("LUNG", ROOT.parents[1])) / "research/treatment"
import importlib.util

spec = importlib.util.spec_from_file_location(
    "comparison_kernels", CODE / "morphology/kernels.py"
)
kernels = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = kernels
spec.loader.exec_module(kernels)
families, scaffold = kernels.families, kernels.scaffold


def read(f, **kw):
    return pd.read_csv(
        ROOT / f,
        keep_default_na=False,
        float_precision="round_trip",
        low_memory=False,
        **kw,
    )


def stamp(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def emit(path, tab, check=False):
    p = HERE / path
    if isinstance(tab, dict):
        data = (
            json.dumps(tab, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
        ).encode()
    elif isinstance(tab, bytes):
        data = tab
    else:
        data = tab.to_csv(
            index=False, lineterminator="\n", float_format="%.14g"
        ).encode()
    if p.suffix == ".gz":
        data = gzip.compress(data, mtime=0)
    if check:
        if p.read_bytes() != data:
            raise ValueError("Stale " + str(p))
    else:
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)


def chemistry(v):
    if not v.key.is_unique or not v.key.is_monotonic_increasing:
        raise ValueError("Parent order")
    mol = [Chem.MolFromSmiles(x) for x in v.smiles]
    if [Chem.MolToInchiKey(m) for m in mol] != list(v.key):
        raise ValueError("Unverified structure")
    maker = rdFingerprintGenerator.GetMorganGenerator(
        radius=2, fpSize=2048, includeChirality=False
    )
    fp = [maker.GetFingerprint(m) for m in mol]
    chem = np.array([DataStructs.BulkTanimotoSimilarity(x, fp) for x in fp])
    group = families(v.key.to_numpy(), chem, [scaffold(m) for m in mol])
    return chem, group


def registry():
    if D == "copd":
        v = (
            read("airway/reference.csv")
            .query("source_id!='CHEMBL474579'")
            .rename(columns={"inchikey": "key", "entry": "code"})
        )
        v["source"] = "Prestwick"
    elif D == "osteo":
        v = (
            read("morphology/parents.csv")
            .query("excluded==''")
            .rename(columns={"series": "source", "parent": "smiles"})
        )
        v["code"] = v.groupby("key").number.transform(
            lambda a: "|".join(map(str, sorted(a)))
        )
        if (
            v.duplicated("key").sum() != 1
            or v[v.key.duplicated()].code.iloc[0] != "22|31"
        ):
            raise ValueError("Unexpected duplicates")
        v = v.drop_duplicates("key")
        # Preserve the exact previously published model input names.
        a = read("cell_state/drugs.csv").set_index("key")
        if set(v.key) != set(a.index):
            raise ValueError("Changed bone inputs")
        v["name"] = v.key.map(a.name)
        v["smiles"] = v.key.map(a.smiles)
    else:
        f = ROOT.parents[1] / "paper_watch/drug_screen/results/held_out_predictions.csv"
        v = read(f, usecols=["parent", "name", "cas"]).rename(
            columns={"parent": "smiles", "cas": "code"}
        )
        v["source"] = "Tau"
        v["key"] = v.smiles.map(lambda x: Chem.MolToInchiKey(Chem.MolFromSmiles(x)))
    v = (
        v[["key", "name", "smiles", "source", "code"]]
        .sort_values("key")
        .reset_index(drop=True)
    )
    if (
        len(v) != N
        or not v.key.is_unique
        or v.name.str.strip().eq("").any()
        or v.duplicated(["source", "code"]).any()
    ):
        raise ValueError("Missing identities")
    v["um"] = ANCHOR
    v["family"] = chemistry(v)[1]
    v["test"] = v.source.ne("signaling")
    old = set(read("drug_readouts/rankings.csv.gz", usecols=["key"]).key)
    v["previous"] = v.key.isin(old)
    prior = read(
        "extended/enrolled.csv", usecols=["key", "inchikey", "group"]
    ).set_index("inchikey")
    if not prior.index.is_unique:
        raise ValueError("Ambiguous listing")
    v["external_id"] = v.key.map(prior.key).fillna("")
    v["listing"] = v.key.map(prior.group).fillna("outside")
    v["listed"] = v.listing.isin(["original", "added"])
    return v


def setup(check=False):
    v = registry()
    emit("compounds.csv", v, check)
    print(
        D,
        len(v),
        v.family.nunique(),
        "families",
        int(v.test.sum()),
        "targets",
        int(v.previous.sum()),
        "previous",
        int(v.listed.sum()),
        "listed",
        int(v.groupby("family").size().max()),
        "largest",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    setup(**vars(p.parse_args()))
