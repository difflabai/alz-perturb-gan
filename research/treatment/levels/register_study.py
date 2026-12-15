"""Register a 24 h experiment by plate, repeat, material and concentration."""

import argparse
import hashlib
import re
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem.MolStandardize import rdMolStandardize as std

from models import ARCHIVE, HERE

SOURCES = {
    "hashTable_metadata.txt.gz": "98a65191d343d149c5742cf6e7b734d403e853d165da800fa2daea41b978a2ff",
    "screen_cell.annotations.txt.gz": "5db11591747a49f07ceb90a070971d60816591911f1022171adba7d8d032f379",
    "screen_gene.annotations.txt.gz": "fbe43028cfb75dc5ebf383cbbbb100da6b51e7be8e2e74f6354f7c59b9fda7c2",
    "geneinfo_beta.txt": "e739d06bad42ff9285c00b778e65d8999425062a3375cc7e7cdab0e7154490b5",
}
FIELDS = [
    "cell_line",
    "dose_unit",
    "dose_value",
    "chembl-ID",
    "perturbation",
    "time",
    "replicate",
    "plate",
    "well",
]


def source(path, sep="\t", **kwargs):
    if hashlib.sha256(path.read_bytes()).hexdigest() != SOURCES[path.name]:
        raise ValueError(path.name + " changed")
    return pd.read_csv(path, sep=sep, **kwargs)


def read(node):
    if hasattr(node, "keys"):
        v = node["categories"][:]
        if v.dtype.kind == "O":
            v = v.astype(str)
        return pd.Categorical.from_codes(node["codes"][:], v)
    v = node[:]
    return v.astype(str) if v.dtype.kind == "O" else v


def observations(cache):
    with h5py.File(cache / "sci3full.h5ad") as f:
        obs = pd.DataFrame({s: read(f["obs"][s]) for s in FIELDS})
        cells = source(cache / "screen_cell.annotations.txt.gz", header=None)
        np.testing.assert_array_equal(cells.iloc[:, 0], read(f["obs/cell_barcode"]))
    obs = obs[obs.time == 24].copy()
    assert len(obs) == 680685 and obs.dose_unit.eq("nM").all()
    keys = source(cache / "hashTable_metadata.txt.gz")
    wells = obs.drop_duplicates().merge(
        keys,
        left_on=["plate", "well"],
        right_on=["plate_oligo", "well_oligo"],
        how="left",
        validate="1:1",
        suffixes=("", "_raw"),
    )
    for a, b in [
        ("dose_value", "dose"),
        ("cell_type", "cell_line"),
        ("time", "time_point"),
        ("replicate", "replicate_raw"),
    ]:
        np.testing.assert_array_equal(wells[a], wells[b])
    if not wells.vehicle.equals(wells.perturbation.eq("control")):
        raise ValueError("Incorrect control")
    return obs, wells.rename(columns={"chembl-ID": "key", "name": "material"})


def structure(s):
    mol = Chem.MolFromSmiles(s)
    parent = std.Uncharger().uncharge(std.FragmentParent(mol))
    return Chem.MolToInchiKey(parent)


def matches(wells):
    panel = pd.read_csv(ARCHIVE / "universe.csv").query("role=='listed'")
    a = wells[~wells.vehicle][
        ["key", "material", "perturbation", "SMILES", "catalog_number"]
    ].drop_duplicates()
    unique = a.groupby("key").catalog_number.nunique()
    singular = a.groupby("catalog_number").key.nunique()
    a = a.merge(panel[["key", "name", "inchikey"]], on="key", validate="m:1")
    a["source_parent"] = a.SMILES.map(structure)
    a["reason"] = [
        "ambiguous identifier"
        if unique[k] != 1 or singular[c] != 1 or not re.fullmatch("CHEMBL[0-9]+", k)
        else "parent mismatch"
        if src != dst
        else "matched"
        for k, c, src, dst in zip(a.key, a.catalog_number, a.source_parent, a.inchikey)
    ]
    return a.drop(columns=["SMILES"]).sort_values(["key", "catalog_number"])


def roster(obs, match):
    use = match[match.reason == "matched"]
    ids = use.set_index("perturbation").key
    cols = ["plate", "cell_line", "replicate", "perturbation", "dose_value"]
    counts = obs.groupby(cols, observed=True).size().rename("cells").reset_index()
    counts["key"] = (
        counts.perturbation.astype(object)
        .map(ids)
        .where(counts.perturbation != "control", "control")
    )
    counts = counts[counts.key.notna()].copy()
    counts["level"] = counts.dose_value / 1000
    counts = (
        counts.drop(columns="dose_value")
        .sort_values(["plate", "key", "level"])
        .reset_index(drop=True)
    )
    counts["group"] = counts.index
    ctr = counts[counts.key == "control"].set_index(["plate", "cell_line", "replicate"])
    assert len(ctr) == 48 and ctr.cells.min() >= 20
    counts["vehicle"] = ctr.group.loc[
        pd.MultiIndex.from_frame(counts[["plate", "cell_line", "replicate"]])
    ].to_numpy()
    return counts


def plan(counts, match):
    current = pd.read_csv(HERE.parent / "coverage/current.csv").set_index("key")
    audit = pd.read_csv(HERE.parent / "coverage/audit.csv").set_index("key")
    peaks = audit.original_peak.fillna(audit.second_peak)
    name = match.set_index("key").name.to_dict()
    rows = []
    for (key, line), df in counts[counts.key != "control"].groupby(
        ["key", "cell_line"], observed=True
    ):
        exp = df[df.cells >= 20].groupby("level").replicate.nunique()
        levels = sorted(exp.index[exp == 2], reverse=True)
        seen = sorted([x for x in levels if x <= peaks[key]], reverse=True)
        hi = seen[0] if seen else None
        lo = next((x for x in seen if x <= hi / 2), None)
        rows.append(
            {
                "key": key,
                "name": name[key],
                "line": line,
                "status": current.loc[key, "result"],
                "peak": peaks[key],
                "replicated_levels": len(levels),
                "upper": hi,
                "lower": lo,
                "new_pair": lo is not None
                and current.loc[key, "result"] == "Too little data",
            }
        )
    return pd.DataFrame(rows).sort_values(["key", "line"])


def gene_map(cache, lincs):
    raw = source(cache / "screen_gene.annotations.txt.gz", sep=" ")
    raw["ensembl_id"] = raw.id.str.split(".").str[0]
    with h5py.File(cache / "sci3full.h5ad") as f:
        names = np.asarray(read(f["var/ensembl_id"]))
        if names[0] != "id gene_short_name":
            raise ValueError("Different annotation")
        np.testing.assert_array_equal(names[1:], raw.ensembl_id)
    human = raw.ensembl_id.str.startswith("ENSG").to_numpy()
    unique = raw[human & ~raw.ensembl_id.duplicated(keep=False)].copy()
    unique["raw_index"] = unique.index
    beta = source(lincs / "geneinfo_beta.txt", keep_default_na=False).query(
        "feature_space=='landmark'"
    )
    assert beta.ensembl_id.is_unique and beta.gene_symbol.is_unique
    g = beta[["gene_symbol", "ensembl_id"]].merge(
        unique, on="ensembl_id", validate="1:1"
    )
    return human, g[
        ["gene_symbol", "ensembl_id", "gene_short_name", "raw_index"]
    ].sort_values("gene_symbol")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("lincs", type=Path)
    args = p.parse_args()
    obs, wells = observations(args.cache)
    match = matches(wells)
    counts = roster(obs, match)
    plans = plan(counts, match)
    human, genes = gene_map(args.cache, args.lincs)
    for stem, data in [
        ("materials", match),
        ("plates", counts),
        ("plan", plans),
        ("genes", genes),
    ]:
        data.to_csv(HERE / (stem + ".csv"), index=False, float_format="%.17g")
    print(len(genes), match.reason.value_counts(), plans.groupby("line").new_pair.sum())
