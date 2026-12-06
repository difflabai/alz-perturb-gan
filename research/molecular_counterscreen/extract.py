"""Recover the dose-matched PRISM measurements and join the original compound catalogue."""

import argparse
import hashlib
import json
import urllib.request
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from catalogue import STUDY, catalogue
from rdkit import Chem, RDLogger
from rdkit.Chem.MolStandardize import rdMolStandardize
from rdkit.Chem.Scaffolds import MurckoScaffold

ROOT = Path(__file__).resolve().parent
FILES = {
    "primary": [
        (20237709, "47ee90bbca457ed07c238f1803018033"),
        (20237715, "ec1da11ef0710944269cdd783b5bd341"),
        (20237718, "580b9f0b5118d44f473ffa4efac7e0c2"),
    ],
    "secondary": [
        (20237757, "3d53c46ea6476eaadb4615a266f77110"),
        (20237763, "54765b3639f91cede751378d694e3583"),
        (20237769, "6737b4aa9fd85404fd2f0cf825b037e4"),
    ],
}
SUFFIXES = [
    "replicate-collapsed-logfold-change",
    "replicate-collapsed-treatment-info",
    "cell-line-info",
]
SPECTATORS = {"[Na+]", "[K+]", "[Li+]", "[Cl-]", "[Br-]", "[I-]", "Cl", "Br", "O"}
UNCHARGE = rdMolStandardize.Uncharger()


@lru_cache(maxsize=20000)
def identity(smiles):
    if not isinstance(smiles, str) or not smiles.strip():
        return None, None
    variants = []
    for annotation in set(smiles.split(",")):
        mol = Chem.MolFromSmiles(annotation.strip())
        if mol is None:
            return None, None
        fragments = [
            f
            for f in Chem.GetMolFrags(mol, asMols=True)
            if Chem.MolToSmiles(f) not in SPECTATORS
        ]
        if len(fragments) != 1 or not any(
            a.GetAtomicNum() == 6 for a in fragments[0].GetAtoms()
        ):
            return None, None
        parent = UNCHARGE.uncharge(fragments[0])
        key = Chem.MolToInchiKey(parent)
        scaffold = MurckoScaffold.MurckoScaffoldSmiles(
            mol=parent, includeChirality=False
        )
        if not key:
            return None, None
        variants.append((key, scaffold or "acyclic"))
    return variants[0] if len(set(variants)) == 1 else (None, None)


def source(cache, stage):
    paths = []
    for suffix, (fid, check) in zip(SUFFIXES, FILES[stage], strict=True):
        p = cache / f"{stage}-screen-{suffix}.csv"
        if not p.exists():
            with urllib.request.urlopen(
                f"https://ndownloader.figshare.com/files/{fid}", timeout=120
            ) as response:
                raw = response.read()
            if hashlib.md5(raw).hexdigest() != check:
                raise ValueError(f"download checksum mismatch for {p.name}")
            p.write_bytes(raw)
        if hashlib.md5(p.read_bytes()).hexdigest() != check:
            raise ValueError(f"source checksum mismatch for {p.name}")
        paths.append(p)
    return paths


def measure(cache, stage, wanted):
    matrix_file, treatments_file, lines_file = source(cache, stage)
    treatments = pd.read_csv(treatments_file).query("dose == 2.5").copy()
    treatments["point"] = [identity(s)[0] for s in treatments.smiles]
    treatments = treatments[treatments.point.isin(wanted)].set_index("column_name")
    matrix = pd.read_csv(matrix_file, index_col=0)
    lines = pd.read_csv(lines_file).set_index("row_name")
    lines = lines.loc[lines.passed_str_profiling.eq(True)]
    lines = lines.loc[lines.index.intersection(matrix.index)]
    if not lines.depmap_id.is_unique or not treatments.index.is_unique:
        raise ValueError("duplicate source identities")
    # Collapse technical columns within each line before counting independent cell lines.
    matrix = (
        matrix.loc[lines.index, treatments.index].T.groupby(treatments.point).median().T
    )
    excluded = {
        "alz": ["central_nervous_system", "peripheral_nervous_system"],
        "osteo": ["bone"],
        "copd": ["lung"],
    }[STUDY]
    non_target = matrix.loc[
        ~lines.primary_tissue.isin(excluded) & lines.primary_tissue.notna()
    ]
    data = pd.DataFrame(
        {
            "other_lines": non_target.count(),
            "proxy": non_target.median().where(non_target.count() >= 100),
        }
    )
    if STUDY != "alz":
        tissue = (
            lines.secondary_tissue.eq("osteosarcoma")
            if STUDY == "osteo"
            else lines.ccle_name.eq("A549_LUNG")
        )
        target = matrix.loc[tissue]
        need = 3 if STUDY == "osteo" else 1
        data["target_lines"] = target.count()
        data["target"] = target.median().where(target.count() >= need)
    return data.add_prefix(stage + "_")


def write(frame, name, out):
    frame.to_csv(out / name, index=False, float_format="%.12g")


def main(cache, out):
    RDLogger.DisableLog("rdApp.warning")
    cache.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    repo = ROOT.parents[1]
    sources = json.loads((ROOT / "sources.json").read_text())
    for path, expected in sources["catalogue_sha256"].items():
        if hashlib.sha256((repo / path).read_bytes()).hexdigest() != expected:
            raise ValueError(f"original screening input changed: {path}")
    catalog = catalogue(repo)
    identities = [identity(s) for s in catalog.smiles]
    catalog[["point", "scaffold"]] = pd.DataFrame(identities, index=catalog.index)
    wanted = set(catalog.point.dropna())
    for stage in FILES:
        catalog = catalog.join(
            measure(cache, stage, wanted), on="point", validate="many_to_one"
        )
    if STUDY != "alz":
        catalog["fold"] = catalog.scaffold.map(
            lambda s: (
                int(hashlib.sha256(s.encode()).hexdigest()[:16], 16) % 5
                if isinstance(s, str)
                else np.nan
            )
        )
        catalog["target"] = catalog.primary_target
    catalog = catalog.drop(columns="smiles")
    write(catalog, "coverage.csv", out)
    valid = catalog.dropna(subset=["point", "primary_proxy", "target", "fold"]).copy()
    if (valid.groupby("point").fold.nunique() != 1).any():
        raise ValueError("standardized identity crosses folds")
    if (valid.groupby("point").target.nunique() > 1).any():
        raise ValueError("discordant labels for the same chemical parent")
    valid = valid.drop_duplicates("point").sort_values("point")
    valid = valid.rename(columns={"primary_proxy": "proxy"})
    dev = valid[valid.fold != 4].copy()
    test = valid[valid.fold == 4].copy()
    if not set(dev.point).isdisjoint(test.point) or not len(dev) or not len(test):
        raise ValueError("invalid chemical split")
    dev["compound"] = "pooled development compounds"
    test["compound"] = test.point
    write(dev[["compound", "point", "proxy", "target"]], "development.csv", out)
    write(test[["compound", "point", "proxy"]], "reserved_inputs.csv", out)
    write(test[["point", "target"]], "outcomes.csv", out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--out", type=Path, default=ROOT)
    args = parser.parse_args()
    main(args.cache, args.out)
