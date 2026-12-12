"""Lock plasma unbound predictions using structures only from the clinical source."""

import argparse
import hashlib
import json
import sys
from functools import cache
from pathlib import Path

import numpy as np
import openpyxl
import pandas as pd
from rdkit import Chem, rdBase
from rdkit.Chem.Scaffolds.MurckoScaffold import MurckoScaffoldSmiles
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import Ridge

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "brain_exposure"))
from inputs import parent
from predict import features, fit

CLINICAL = "41467_2023_40064_MOESM4_ESM.xlsx"
DIGEST = "6b7681c4cc51670740ca8a20a6317927e47fe3672ae768b5ac4ab2512f06c640"
TRAIN = "54c9520f4b6e04419b18bab7335583c3865d86fc53db40f74c2cff1577c8ec1b"
METHODS = ("median", "nearest", "logp", "trees", "ridge")
SEED = 20261212


def save(name, d, write):
    p = HERE / (name + ".csv")
    if write:
        d.to_csv(p, index=False, float_format="%.10g")
    else:
        pd.testing.assert_frame_equal(
            d.reset_index(drop=True),
            pd.read_csv(p, keep_default_na=False, na_values=[""]),
            check_dtype=False,
            rtol=1e-6,
            atol=1e-8,
        )


def verify(p, expected):
    if hashlib.sha256(p.read_bytes()).hexdigest() != expected:
        raise ValueError(p)
    return p


def source(folder):
    b = openpyxl.load_workbook(
        verify(folder / CLINICAL, DIGEST), data_only=True, read_only=True
    )
    try:
        sheet = b["S Data 2"]
        assert sheet.max_row == 1961
        start = next(sheet.iter_rows(min_row=3, max_row=3, max_col=5, values_only=True))
        assert start[-1] == "drugcentral smiles"
        yield from enumerate(sheet.iter_rows(min_row=4, max_col=5, values_only=True), 4)
    finally:
        b.close()


@cache
def molecule(smiles):
    if not smiles:
        return "", "", "", ""
    key, smi = parent(smiles)
    if not key:
        return "", "", "", ""
    with rdBase.BlockLogs():
        mol = Chem.MolFromSmiles(smi)
        full = Chem.MolToInchiKey(mol)
        group = MurckoScaffoldSmiles(mol=mol, includeChirality=False) or key
    assert full.startswith(key + "-")
    return key, smi, full, group


def identities(folder):
    rows = []
    for i, (_, name, _, _, smiles) in source(folder):
        key, smi, full, group = molecule(smiles)
        if key:
            rows.append([i, name, key, smi, full, group])
    return pd.DataFrame(rows, columns=["row", "name", "key", "parent", "full", "group"])


def panels(lung, bone):
    a = HERE.parent
    c = lung / "research/treatment"
    o = bone / "research/treatment"
    rows = []
    records = []

    def register(path, root, disease):
        records.append(
            [
                disease,
                str(path.relative_to(root)),
                hashlib.sha256(path.read_bytes()).hexdigest(),
            ]
        )

    def add(disease, panel, name, structure, level=None, kind="CellGemma"):
        k, s, f, g = molecule(structure)
        assert k and name
        rows.append(
            [
                disease,
                panel,
                name,
                kind,
                None if level is None else float(level) * 1000,
                k,
                s,
                f,
                g,
            ]
        )
        return k

    for disease, root, studies in [
        ("Alzheimer", a, ["current_v17"]),
        ("COPD", c, [".", "growth", "basal"]),
        ("bone", o, [".", "exposure", "bisphosphonate"]),
    ]:
        for rel in studies:
            file = root / rel / "panel.json"
            register(file, root, disease)
            for d in json.loads(file.read_text()):
                add(
                    disease,
                    "original" if rel == "." else rel,
                    d["name"],
                    d["smiles"],
                    d["um"],
                )

    def read(root, disease, name):
        p = root / name
        register(p, root, disease)
        return pd.read_csv(p)

    for r in read(a, "shared", "ephx2/panel.csv").itertuples():
        assert add("shared", "sEH", r.name, r.smiles, r.um) == r.key
    confirmations = read(a, "Alzheimer", "glia/confirmation.csv")
    glia = read(a, "Alzheimer", "glia/registry.csv")
    subset = glia[glia.code.isin(confirmations.loc[confirmations.confirmed, "code"])]
    assert len(subset) == 8
    for r in subset.itertuples():
        assert add("Alzheimer", "glia", r.drug, r.parent, 1, "rat counts") == r.key
    for disease, root, label, rel in [
        ("COPD", c, "HDAC6", "hdac6/panel.csv"),
        ("bone", o, "FFAR", "ffar4/ligands/references.csv"),
    ]:
        for r in read(root, disease, rel).itertuples():
            assert add(disease, label, r.name, r.smiles, kind="probe") == r.key
    k = add(
        "COPD",
        "HDAC6",
        "CHEMBL5410192",
        "CS(=O)(=O)NCC(Nc1ncc(-c2nnc(C(F)F)o2)cn1)c1ccc(OC(F)(F)F)cc1",
        kind="probe",
    )
    assert k == "RJVSECRBBVXPCQ"
    das = read(a, "shared", "kinases/pubchem.csv").set_index("name").loc["Dasatinib"]
    assert add("bone", "D+Q", "dasatinib", das.parent, kind="component") == das.key
    return (
        pd.DataFrame(
            rows,
            columns=[
                "disease",
                "panel",
                "name",
                "basis",
                "nominal_nM",
                "key",
                "parent",
                "full",
                "group",
            ],
        ),
        pd.DataFrame(records, columns=["disease", "file", "sha256"]),
    )


def prepare(folder, held):
    x = pd.read_csv(verify(folder / "ppbr_az.tab", TRAIN), sep="\t")
    h = x[x.Species.eq("Homo sapiens")].copy()
    assert len(h) == 1614
    ids = [molecule(smi)[:2] for smi in h.Drug]
    h[["key", "parent"]] = pd.DataFrame(ids, index=h.index)
    ok = (h.key != "") & h.Y.ge(0) & h.Y.lt(100)
    h = h[ok].copy()
    h["log_ratio"] = np.log10(1 - h.Y / 100)
    t = h[~h.key.isin(held)]
    z = t.groupby("key", as_index=False).agg(
        parent=("parent", "first"), log_ratio=("log_ratio", "median")
    )
    assert z.key.is_unique and not set(z.key) & held
    counts = {
        "human": 1614,
        "valid": len(h),
        "parents": h.key.nunique(),
        "eligible": len(z),
    }
    return z, pd.DataFrame([counts])


def model(t, x):
    fit1 = fit(t, x)
    assert not fit1.in_fit.any()
    a, b = [np.stack([features(s)[1] for s in g.parent]) for g in (t, x)]
    logp = a[:, [1]]
    center = logp.mean()
    scale = logp.std()
    line = Ridge(alpha=1).fit((logp - center) / scale, t.log_ratio)
    fit1["logp"] = 10 ** line.predict((b[:, [1]] - center) / scale)
    trees = ExtraTreesRegressor(
        n_estimators=256, min_samples_leaf=3, random_state=SEED, n_jobs=1
    )
    fit1["trees"] = 10 ** trees.fit(a, t.log_ratio).predict(b)
    out = fit1[["key", "train_n", "max_tc", "nearest_key", *METHODS]].copy()
    out[list(METHODS)] = out[list(METHODS)].clip(upper=1)
    assert out[list(METHODS)].gt(0).all().all()
    return out


def main(folder, lung, bone, write):
    clinical = identities(folder)
    project, inputs = panels(lung, bone)
    test = pd.concat([clinical, project], ignore_index=True)
    # One fixed prediction per connectivity. Clinical spelling comes first.
    test = (
        test.drop_duplicates("key")[["key", "parent"]]
        .sort_values("key")
        .reset_index(drop=True)
    )
    train, audit = prepare(folder, set(test.key))
    audit["clinical_rows"] = len(clinical)
    audit["clinical_parents"] = clinical.key.nunique()
    audit["candidates"] = project.key.nunique()
    audit["overlap"] = len(set(clinical.key) & set(project.key))
    idx = np.random.default_rng(SEED).permutation(len(train))
    forecasts = []
    for fraction in (0.25, 0.5, 1.0):
        t = train.iloc[idx[: int(len(idx) * fraction)]].sort_values("key")
        forecasts.append(model(t, test).assign(fraction=fraction))
    for label, data in [
        ("panel", project.drop(columns=["parent", "group"])),
        ("sources", inputs),
        ("counts", audit),
        ("forecasts", pd.concat(forecasts)),
    ]:
        save(label, data, write)
    print(audit.to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    ap.add_argument("lung", type=Path)
    ap.add_argument("bone", type=Path)
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args()
    main(args.folder, args.lung, args.bone, args.write)
