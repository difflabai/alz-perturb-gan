"""Choose one compound-level retest without reading any response columns."""

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator

import repeat_roster as rr
from repeat_roster import ADD, DOSE, HERE, LEVEL, OLD, OUT, PLATE, D, read

LUNG = Path(os.environ["LUNG"]) / "research/treatment"
module = importlib.util.spec_from_file_location(
    "retest_chemistry", LUNG / "morphology" / "kernels.py"
)
kernels = importlib.util.module_from_spec(module)
module.loader.exec_module(kernels)

P = HERE / "retest"
LINCS_SHA = "a71fca6de41dcc46a5063858be7e04155f3c09832c8b3fb35814f03db8d9fdff"
FOLDS = 4
FRACTIONS = (0.25, 0.50, 1.0)
K = 5


def save(path, x, check):
    rr.save(P / path, x, check)


def digest(f):
    with f.open("rb") as h:
        return hashlib.file_digest(h, "sha256").hexdigest()


def hashid(x):
    return hashlib.sha256(("retest-dec20|" + x).encode()).hexdigest()


def choices(a, info):
    ids = a[a.set.eq("test") & a[DOSE].le(10) & a.plates.ge(2)].copy()
    if ids.duplicated(LEVEL).any() or info.duplicated(PLATE).any():
        raise ValueError("Duplicate level or plate")
    x = ids[
        LEVEL + ["peak", "name", "inchikey", "block", "origin", "rule", "plates"]
    ].merge(info, on=LEVEL, validate="1:m")
    if (
        len(x) != ids.plates.sum()
        or not x.groupby(LEVEL).plates.first().eq(x.groupby(LEVEL).size()).all()
    ):
        raise ValueError("Unequal plate count")
    x["series"] = x.rna_plate.str.split("_").str[0]
    if x.rna_plate.str.count("_").min() < 2 or not x.series.str.len().gt(0).all():
        raise ValueError("Unknown plate identifier")
    x = x.sort_values(["rank", "rna_plate"], ignore_index=True)
    group = x.groupby([*LEVEL, "series"])
    x["n"] = group.key.transform("size")
    x["order"] = group.cumcount() + 1
    q = x.loc[x.n.ge(2) & x.order.eq(1)].copy()
    q["plausible"] = q[DOSE].le(q.peak)
    q = q.sort_values(
        ["key", "plausible", DOSE, "rank", "series"],
        ascending=[True, False, False, True, True],
    )
    v = q.drop_duplicates("key").reset_index(drop=True)
    p = x.merge(v[LEVEL + ["series"]], on=[*LEVEL, "series"], validate="m:1")
    return v, p.sort_values(["key", "order"], ignore_index=True)


def inputs():
    table = read(OUT / "allocation.csv.gz")
    rows = []
    for src, origin in [(OLD, "listed"), (ADD, "wider")]:
        t = read(src + "plates.csv.gz", PLATE + ["rank", "controls"])
        rows.append(
            t[t.key.isin(table.key[(table.origin == origin) & (table.set == "test")])]
        )
    raw = pd.concat(rows, ignore_index=True)
    if (
        not raw.rna_plate.map(
            lambda x: hashlib.sha256(("well-review-20261216|" + x).encode()).hexdigest()
        )
        .eq(raw["rank"])
        .all()
    ):
        raise ValueError("Wrong plate order")
    return choices(table, raw)


def chemistry(x):
    mol = [Chem.MolFromSmiles(k) for k in x.smiles]
    if (
        not mol
        or any(m is None for m in mol)
        or [Chem.MolToInchiKey(m) for m in mol] != list(x.inchikey)
    ):
        raise ValueError("Wrong registry")
    maker = rdFingerprintGenerator.GetMorganGenerator(
        radius=2, fpSize=2048, includeChirality=False
    )
    fp = [maker.GetFingerprint(m) for m in mol]
    w = np.empty((len(fp), len(fp)))
    for i, m in enumerate(fp):
        w[i, :] = DataStructs.BulkTanimotoSimilarity(m, fp)
    return w, kernels.families(
        x.inchikey.to_numpy(), w, [kernels.scaffold(m) for m in mol]
    )


def resolve(v, source):
    if digest(source) != LINCS_SHA:
        raise ValueError("Wrong LINCS dictionary")
    info = pd.read_csv(
        source,
        sep="\t",
        dtype=str,
        usecols=["canonical_smiles", "inchi_key"],
        keep_default_na=False,
    ).drop_duplicates()
    opts = {}
    for smiles, k in info[info.inchi_key.isin(v.inchikey)].itertuples(
        index=False, name=None
    ):
        if not smiles:
            continue
        m = Chem.MolFromSmiles(smiles)
        if m is not None and m.GetNumAtoms() and Chem.MolToInchiKey(m) == k:
            normalized = Chem.MolToSmiles(m)
            if Chem.MolToInchiKey(Chem.MolFromSmiles(normalized)) == k:
                opts.setdefault(k, set()).add(normalized)
    q = v.copy()
    q["options"] = (
        q.inchikey.map({k: len(o) for k, o in opts.items()}).fillna(0).astype(int)
    )
    q["smiles"] = q.inchikey.map({k: min(o) for k, o in opts.items()})
    return q


def assign(t):
    x = t.copy()
    cnt = (
        x.groupby("series")
        .size()
        .sort_index()
        .sort_values(ascending=False, kind="stable")
    )
    load = np.zeros(FOLDS, int)
    label = {}
    for k, n in cnt.items():
        f = int(load.argmin())
        label[k] = f
        load[f] += n
    x["fold"] = x.series.map(label)
    if (
        0 in load
        or not x.key.is_unique
        or not x.inchikey.is_unique
        or not x.key.is_monotonic_increasing
    ):
        raise ValueError("Failed assignment")
    return x


def subset(x, mask, f):
    if f not in FRACTIONS or mask.dtype != bool:
        raise ValueError("Bad mask")
    group = x.loc[mask, ["family", "fold"]].groupby("family").fold.min().reset_index()
    group["hash"] = group.family.map(hashid)
    use = []
    for k, v in group.groupby("fold"):
        use.extend(
            v.sort_values(["hash", "family"]).family.iloc[: int(np.ceil(f * len(v)))]
        )
    return mask & x.family.isin(use)


def split(x, held, f):
    query = x.fold.eq(held)
    available = (~query) & ~x.family.isin(x.family[query])
    train = subset(x, available, f)
    if (
        not train.any()
        or not query.any()
        or set(x.series[train]) & set(x.series[query])
        or set(x.family[train]) & set(x.family[query])
    ):
        raise ValueError("Wrong outer split")
    return train, query


def inner(x, training, g):
    query = training & x.fold.eq(g)
    fit = training & ~query & ~x.family.isin(x.family[query])
    if (
        not query.any()
        or fit.sum() < 4
        or set(x.series[fit]) & set(x.series[query])
        or set(x.family[fit]) & set(x.family[query])
    ):
        raise ValueError("Wrong inner split")
    return fit, query


def inventory():
    files = [
        HERE / "RETEST_PLAN.md",
        HERE / "retest_roster.py",
        OUT / "allocation.csv.gz",
        P / "compounds.csv",
        P / "plates.csv.gz",
        P / "screen.csv",
        P / "splits.csv",
        P / "excluded.csv",
        OUT / "directions.csv.gz",
        OUT / "cutoffs.csv",
    ]
    return {
        "lincs": LINCS_SHA,
        "files": {str(f.relative_to(HERE)): digest(f) for f in files},
        "grouping": digest(LUNG / "morphology/kernels.py"),
    }


def locked():
    if json.loads((P / "inputs.json").read_text()) != inventory():
        raise ValueError("Changed retest roster")
    return read(P / "compounds.csv"), read(P / "plates.csv.gz")


def run(source, check):
    v, p = inputs()
    screen = resolve(v, source)
    skip = screen[screen.smiles.isna()]
    t = assign(screen.dropna(subset=["smiles"]).reset_index(drop=True))
    _, t["family"] = chemistry(t)
    p = p[p.key.isin(t.key)]
    if (
        not p.groupby("rna_plate").series.nunique().eq(1).all()
        or not t.groupby("block").family.nunique().eq(1).all()
    ):
        raise ValueError("Invalid grouping")
    parts = []
    for f in FRACTIONS:
        for k in range(FOLDS):
            tr, te = split(t, k, f)
            for g in range(FOLDS):
                if k == g:
                    continue
                fit, view = inner(t, tr, g)
                parts.append(
                    {
                        "fraction": f,
                        "fold": k,
                        "inner": g,
                        "test": int(te.sum()),
                        "training": int(tr.sum()),
                        "families": t.loc[tr, "family"].nunique(),
                        "inner_fit": int(fit.sum()),
                        "inner_query": int(view.sum()),
                    }
                )
    for name, data in [
        ("screen.csv", screen),
        ("excluded.csv", skip),
        ("compounds.csv", t),
        ("plates.csv.gz", p),
        ("splits.csv", pd.DataFrame(parts)),
    ]:
        save(name, data, check)
    save("inputs.json", inventory(), check)
    locked()
    print(
        D,
        len(screen),
        len(skip),
        t.family.nunique(),
        t.series.nunique(),
        t.plausible.sum(),
        len(t),
        p.rna_plate.nunique(),
        t.groupby("fold").size().tolist(),
        pd.DataFrame(parts).inner_fit.min(),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("--check", action="store_true")
    run(**vars(parser.parse_args()))
