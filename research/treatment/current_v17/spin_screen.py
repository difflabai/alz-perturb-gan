"""Identify shared drugs, genes and controls using external metadata only."""

import argparse
import json
import os
import re
import unicodedata
from collections import defaultdict
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from rdkit import Chem

import blood_second as bs
from blood_second import cat, cd, lib
from context_data import HERE, D, read, stamp
from v17 import VERSION, WHEEL_SHA256

PLAN = {
    "copd": "4af4a2ff10a955d54c6594381fda872e1edfe9ef",
    "alz": "5552acd716fd7db0c477cf349719a353a342a463",
    "osteo": "500caa510c0341c15303ce664fe72769c73a19af",
}
INPUT = "drug_profiling_raw_counts.h5ad"
SOURCE = "248f33caa57fbc97663dfdb1d6217c17b2c1b35c6f4f278716f6a81cb0eb63ce"
TARGETS = "be65749aa1dbcc68d0930f8ac18126cec5c2bc2c0f232f11e8530dad4ba0585c"
RUNS = {f"MULT-{i}" for i in range(6, 17) if i != 11}
ROOT = HERE / "spin"
STATIC = [
    "SPIN_PLAN.md",
    "spin_screen.py",
    "blood_second.py",
    "three_base.py",
    "blood/second/panel.csv",
    "blood/forecast.json",
    "blood/compounds.csv",
    "blood/second/levels.csv.gz",
    "../formulation.json",
]
DATA = ["wells.csv", "names.csv", "test.csv", "train.csv", "panel.csv", "levels.csv.gz"]


def save(name, value, check):
    cd.publish(ROOT / name, value, check)


def load(name):
    return read(ROOT / name)


def source(folder):
    p = folder / INPUT
    if p.stat().st_size != 5625549747 or stamp(p) != SOURCE:
        raise ValueError("Wrong counts")
    return p


def column(f, k):
    a = f["obs"][k]
    if isinstance(a, h5py.Dataset):
        return a[:]
    v = a["categories"]
    keys = v.asstr()[:] if v.dtype.kind in ("S", "O") else v[:]
    indices = a["codes"][:]
    if indices.min() < 0:
        raise ValueError("Missing well metadata")
    return pd.Categorical.from_codes(indices, categories=keys)


def meta(f):
    t = pd.DataFrame(
        {
            k: column(f, k)
            for k in (
                "sample_id",
                "sample_number",
                "sample_batch",
                "batch",
                "cell_type_coarse",
                "CD3",
            )
        }
    )
    if len(t) != 1097341:
        raise ValueError("Missing labels")
    w = t[t.batch.isin(RUNS)].copy()
    v = (
        w.assign(cell=w.cell_type_coarse == "Myeloid")
        .groupby(["batch", "sample_id", "sample_batch", "sample_number"], observed=True)
        .agg(
            n=("cell", "size"),
            myeloid=("cell", "sum"),
            marker=("CD3", "first"),
            changes=("CD3", "nunique"),
        )
        .reset_index()
    )
    v["marker"] = v.marker.astype(int)
    v["name"] = v.sample_id.str.replace("_CD3", "", regex=False)
    v["control"] = v.name.str.fullmatch("CONTROL_[0-9]+")
    v["arm"] = v.batch.astype(str) + "-" + v.marker.astype(str)
    v = v.sort_values(["arm", "sample_number", "sample_batch"], ignore_index=True)
    v["half"] = -1
    ctrl = v[v.control]
    v.loc[v.control, "half"] = ctrl.groupby("arm").cumcount() % 2
    v["control_cells"] = v.arm.map(ctrl.groupby("arm").myeloid.sum())
    v["eligible"] = ~v.control & v.control_cells.ge(20) & v.myeloid.ge(20)
    if (
        not v.sample_batch.is_unique
        or v.duplicated(["batch", "sample_number"]).any()
        or len(v) != 912
        or v.control.sum() != 130
        or v.changes.max() != 1
        or v.n.sum() != len(w)
        or set(v.marker) != {0, 1}
        or set(v.arm) != set(ctrl.arm)
        or (ctrl.groupby("arm").size() < 2).any()
        or not np.array_equal(
            v.loc[~v.control, "marker"],
            v.loc[~v.control, "sample_id"].str.endswith("_CD3").astype(int),
        )
    ):
        raise ValueError("Incomplete sample or marker assignments")
    return v.drop(columns="changes"), t


def symbols(raw):
    g = pd.Index(raw).str.upper()
    return g[~g.duplicated(keep=False)]


def norm(n):
    return re.sub(r"[\s\-_.,]", "", unicodedata.normalize("NFKC", n).casefold())


SUFFIXES = frozenset(
    [
        "hydrochloride",
        "dihydrochloride",
        "trihydrochloride",
        "hcl",
        "dihcl",
        "phosphate",
        "sodium",
        "disodium",
        "maleate",
        "tartrate",
        "fumarate",
        "calcium",
        "ammonium",
        "mesylate",
        "mesilate",
        "tosylate",
        "ditosylate",
        "potassium",
        "citrate",
        "acetate",
        "hydrate",
        "dihydrate",
        "trihydrate",
        "monohydrate",
        "sulfate",
        "sulphate",
        "malate",
        "hydrobromide",
        "oxalate",
        "succinate",
        "benzoate",
        "bromide",
        "bisulfate",
        "chloride",
        "besylate",
        "besilate",
    ]
)


def parent_name(name):
    words = name.split()
    while len(words) > 1 and words[-1].casefold() in SUFFIXES:
        words.pop()
    return " ".join(words)


def aliases(n):
    n = unicodedata.normalize("NFKC", n)
    # restrict variants to recognizable research codes and counter-ions
    out = [n]
    n2 = re.sub(r"\(([^\(\)]+)\)", " ", n).strip()
    if n2 != n and len(n2) > 4 and not n.startswith("("):
        out.append(n2)
    for h in re.findall(r"\(([^\(\)]+)\)", n):
        out += [
            s
            for s in re.split(r"\s+and\s+|\s+or\s+|, ", h)
            if len(norm(s)) >= 5 and re.fullmatch("[a-zA-Z0-9-]+", s)
        ]
    for k in list(out):
        if (a := parent_name(k)) != k and len(a) > 4:
            out.append(a)
    return list(dict.fromkeys(norm(k) for k in out if len(norm(k)) > 1))


def names(wells, ot, library):
    chem = defaultdict(set)
    targets = defaultdict(set)
    for a, b in zip(library.cmap_name, library.key, strict=True):
        chem[norm(a)].add(b)
    for r in ot.itertuples():
        code = r.parentId or r.id
        for a in [r.name] + [
            s["label"] for s in ([] if r.synonyms is None else r.synonyms)
        ]:
            targets[norm(a)].add(code)
    ref = ot.set_index("id", verify_integrity=True)
    rows = []
    for name in sorted(wells.loc[~wells.control, "name"].unique()):
        x = aliases(name)
        c = sorted({h for k in x for h in targets[k]})
        h = sorted({h for k in x for h in chem[k]})
        match = False
        if len(c) != 1:
            reason = "many parents" if c else "no parent"
        elif len(h) != 1:
            reason = "many library structures" if h else "no library structure"
        elif c[0] not in ref.index or ref.loc[c[0], "inchiKey"] != h[0]:
            reason = "different structure"
        else:
            match = True
            reason = "name agreement"
            r = ref.loc[c[0]]
            mol = Chem.MolFromSmiles(r.canonicalSmiles)
            if (
                mol is None
                or Chem.MolToInchiKey(mol) != h[0]
                or "." in r.canonicalSmiles
                or pd.notna(r.parentId)
            ):
                raise ValueError("Invalid structure")
        rows.append(
            {
                "name": name,
                "parents": "|".join(c),
                "candidates": "|".join(h),
                "reason": reason,
                "parent": c[0] if match else "",
                "inchikey": h[0] if match else "",
                "match": match,
            }
        )
    out = pd.DataFrame(rows)
    if (
        len(out) != 503
        or out[out.match].groupby("inchikey").parent.nunique().max() != 1
    ):
        raise ValueError("Missing name or conflicting parent")
    return out


def metadata(ids, keys, library):
    s = cat.info()
    s = (
        s[(s.qc_pass == 1) & (s.pert_time == 24) & s.pert_dose.between(0.8, 1.25)]
        .merge(library[["pert_id", "key"]], on="pert_id", validate="m:1")
        .rename(columns={"key": "inchikey"})
    )
    s = s[s.inchikey.isin(keys)].copy()
    s["row"] = ids.get_indexer(s.sig_id)
    s["distance"] = np.abs(np.log2(s.pert_dose)).round(11)
    group = ["inchikey", "cell_iname"]
    s = s.sort_values(group + ["distance", "pert_dose", "sig_id"], ignore_index=True)
    ok = s.row.ge(0)
    closest = s[ok].groupby(group).pert_dose.transform("first")
    s["selected"] = ok & s.pert_dose.eq(closest.reindex(s.index))
    if (
        not s.sig_id.is_unique
        or not s[s.selected].row.is_unique
        or len(ids) != 718157
        or not ids.is_unique
    ):
        raise ValueError("Invalid signatures")
    return s


def enroll(t, ot, c):
    approved = t[(t.marker == 1) & t.eligible & t.match]
    df = (
        approved[["inchikey", "parent"]]
        .drop_duplicates()
        .sort_values("inchikey", ignore_index=True)
    )
    inputs = ot.set_index("id").loc[df.parent]
    df["drug"] = inputs.name.str.lower().to_numpy()
    df["SMILES"] = inputs.canonicalSmiles.to_numpy()
    df["wells"] = df.inchikey.map(approved.groupby("inchikey").size())
    orig = read(HERE / "blood" / "second" / "levels.csv.gz")
    train = c[c.inchikey.isin(orig[orig.selected].inchikey)].copy()
    parents = bs.structural(
        pd.concat([df, train])[["inchikey", "SMILES"]].rename(
            columns={"inchikey": "key", "SMILES": "smiles"}
        )
    )
    for data in [train, df]:
        data["family"] = data.inchikey.map(parents)
        if data.family.isna().any() or not data.inchikey.is_unique:
            raise ValueError("Ambiguous structure")
    train = train[["inchikey", "drug", "family"]]
    train["training"] = ~train.family.isin(df.family)
    df["previous"] = df.inchikey.isin(c[c.eligible].inchikey)
    if (len(df), len(train), train.training.sum()) != (166, 107, 86):
        raise ValueError("Changed coverage")
    return train, df


def receipts():
    return {
        "release": VERSION,
        "wheel": WHEEL_SHA256,
        "plan": PLAN[D],
        "study": D,
        "dataset": SOURCE,
        "parents": TARGETS,
        "source": {k: stamp(HERE / k) for k in STATIC},
        "files": {k: stamp(ROOT / k) for k in DATA},
        "lincs": {**cat.PINS, "matrix": lib.ETAG},
    }


def frozen():
    if json.loads((ROOT / "source.json").read_bytes()) != receipts():
        raise ValueError("Inputs changed")
    a = load("test.csv")
    return a[a.test].reset_index(drop=True)


def run(folder, check):
    p = Path(os.environ["TARGETS"]) / "drug_molecule" / "00000000.parquet"
    if stamp(p) != TARGETS:
        raise ValueError("Wrong drug catalogue")
    ot = pd.read_parquet(p)
    with h5py.File(source(folder), "r") as f:
        wells, _ = meta(f)
        external = symbols(f["var"]["_index"].asstr()[:])
    library = cat.library()
    c = bs.catalog()
    n = names(wells, ot, library)
    wells["inchikey"] = wells.name.map(n.set_index("name").inchikey).fillna("")
    wells["parent"] = wells.name.map(n.set_index("name").parent).fillna("")
    wells["match"] = wells.parent.ne("")
    train, df = enroll(wells, ot, c)
    with h5py.File(Path(os.environ["LINCS"]) / "cp_coeff_mat.gctx", "r") as a:
        ids = pd.Index(a["0/META/COL/id"][:].astype(str).ravel())
    s = metadata(ids, df.inchikey, library)
    valid = s[s.selected]
    df["test"] = df.inchikey.isin(valid.inchikey)
    df["lines"] = (
        df.inchikey.map(valid.groupby("inchikey").cell_iname.nunique())
        .fillna(0)
        .astype(int)
    )
    df["main"] = df.inchikey.map(
        wells[wells.eligible & wells.marker.eq(1) & wells.match]
        .groupby("inchikey")
        .batch.nunique()
    )
    if df.test.sum() != 128 or not df.inchikey.is_unique or not df.parent.is_unique:
        raise ValueError("Changed roster")
    genes = read(HERE / "blood" / "second" / "panel.csv")
    panel = genes[genes.gene.isin(external)].copy()
    for name, frame in zip(DATA, [wells, n, df, train, panel, s], strict=True):
        save(name, frame, check)
    save("source.json", receipts(), check)
    print(
        D,
        len(train),
        train.training.sum(),
        len(frozen()),
        len(panel),
        panel.landmark.sum(),
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    run(a.folder, a.check)
