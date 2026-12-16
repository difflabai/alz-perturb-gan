"""Define training outcomes and masked comparisons. Write test labels separately."""

import argparse
import gzip
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from recover_nci import roster

# isort: off
from aggregate import CACHE, read, read_nci, screening, verify
from crosscheck import FILES, ctrp
# isort: on


DIGESTS = {
    "matched.csv": "0815ee05ee9ab7494d3852abcd28a397e83d49df8488bb00851ab7f28a33395f",
    "new.csv": "0bf933e37eff0544d3a4820b776d97454b4bcf116ca0d36ab35831ce9a8dc8cb",
    "old.csv": "68b0821e52f22351a95fb3c1600619b0b5a9f9f0e694d197785702467ebc93ad",
    "roster.csv": "ca6398b61f1e31238d198ee2c56ec0ea4cc4946f200bc8e4815f564a3b41d99f",
}
KEY = ["key", "source", "level", "prism_level"]
PRISM = sorted(10 / 4**i for i in range(8))
FIELDS = [
    "median",
    "mean",
    "q10",
    "q25",
    "q75",
    "q90",
    "sd",
    "below80",
    "below50",
    "above120",
    "iqr",
    "lung",
    "n",
]


def output(name, frame, check):
    text = frame.to_csv(index=False, float_format="%.15g", lineterminator="\n")
    data = (
        gzip.compress(text.encode(), mtime=0) if name.endswith(".gz") else text.encode()
    )
    path = Path(name)
    if check:
        if path.read_bytes() != data:
            raise ValueError(name)
    else:
        path.write_bytes(data)


def inputs(files, cache, keys):
    frame = read(cache / "growth.csv.gz")
    frame = frame[frame.key.isin(keys)].set_index(["key", "anchor"])
    cols = read(cache / "links.csv.gz")
    cols = cols[cols.key.isin(keys)].copy()

    def match(d):
        (v,) = [k for k in PRISM if abs(d / k - 1) <= 0.001]
        return v

    cols["anchor"] = cols.dose.map(match)
    matrix = pd.read_csv(files / "20237757", index_col=0, float_precision="round_trip")
    matrix = matrix[~matrix.index.str.endswith("_FAILED_STR")]
    if matrix.shape != (481, 13008) or not matrix.index.is_unique:
        raise ValueError("PRISM matrix")
    data = []
    for (k, d), g in cols.groupby(["key", "anchor"]):
        v = np.exp2(matrix[g.column_name].median(axis=1)) * 100
        r = frame.loc[(k, d)]
        n = v.count()
        if n != r.lines or r.identity != "full":
            raise ValueError("Alignment")
        if n < 100:
            if not pd.isna(r.panel):
                raise ValueError("Few lines")
            continue
        y = v.dropna().values
        if not np.isclose(np.median(y), 100 * r.panel, rtol=1e-12, atol=0):
            raise ValueError("Median")
        lo, q25, q75, hi = np.quantile(y, [0.10, 0.25, 0.75, 0.90])
        # Mean and SD winsorized at 200% for predictors only.
        data.append(
            [
                k,
                d,
                np.median(y),
                np.minimum(y, 200).mean(),
                lo,
                q25,
                q75,
                hi,
                np.minimum(y, 200).std(),
                (y < 80).mean(),
                (y < 50).mean(),
                (y > 120).mean(),
                q75 - q25,
                v["ACH-000681"],
                len(y),
            ]
        )
    x = pd.DataFrame(data, columns=["key", "prism_level", *FIELDS])
    if len(x) != frame.lines.ge(100).sum():
        raise ValueError("Missing levels")
    return x


def panels(nci, files, z):
    verify(nci, DIGESTS)
    link = read(nci / "matched.csv")
    a, b = read_nci(nci / "old.csv"), read_nci(nci / "new.csv")
    lines = b[["PANELNBR", "CELLNBR", "CELLNAME"]].drop_duplicates()
    if len(lines) != 60 or not lines.CELLNAME.is_unique:
        raise ValueError("NCI lines")
    q = []
    for source, table in [("legacy", a), ("HTS384", b)]:
        m, _ = screening(table, link, lines)
        m = m[m.n_ptc.ge(30) & m.n_net.ge(30)]
        q.append(m.assign(source=source))
    cpd, tab, _ = ctrp(files / "archive.zip", z[["key", "inchikey"]])
    q.append(tab[tab.n_ptc.ge(100)].assign(source="CTRP"))
    union = pd.concat(q, ignore_index=True)
    out = union[
        ["key", "source", "dose", "ptc", "net", "n_ptc", "lung_ptc", "bone_ptc"]
    ].rename(columns={"dose": "level"})
    if out.duplicated(["key", "source", "level"]).any() or out.ptc.isna().any():
        raise ValueError("Ambiguous external reading")
    return out, cpd


def join(obs, features):
    x = obs.merge(features[["key", "prism_level", "median"]], on="key", validate="m:m")
    x["fold"] = np.maximum(x.level / x.prism_level, x.prism_level / x.level)
    x = x[x.fold <= 2].copy()
    x = x.sort_values(
        ["key", "source", "level", "fold", "prism_level"]
    ).drop_duplicates(["key", "source", "level"])
    x = x.sort_values(
        ["key", "source", "prism_level", "fold", "level"]
    ).drop_duplicates(["key", "source", "prism_level"])
    return x[x["median"] >= 80].copy()


def run(nci, files, cache, check):
    verify(files, FILES)
    verify(cache, CACHE)
    z = read(Path("families.csv"))
    z = z[z.role.isin(["listed", "development"])]
    q = roster()
    if set(z.key) - set(q.key):
        raise ValueError("Unknown family")
    growth = inputs(files, cache, set(z.key))
    print(
        "Preferred PRISM with features",
        pd.crosstab(z.role, z.key.isin(growth.key)),
        flush=True,
    )
    m, ct = panels(nci, files, z)
    x = (
        join(m, growth)
        .merge(z[["key", "name", "family", "role", "sites"]], on="key", validate="m:1")
        .sort_values(KEY, ignore_index=True)
    )
    g = growth.loc[growth.key.isin(z.key)]
    output("prism_features.csv.gz", g, check)
    train = x[x.role == "development"].copy()
    y = x[x.role == "listed"].copy()
    meta = ["key", "name", "family", "role", "sites", "source", "level", "prism_level"]
    for df in (train, y):
        if df.duplicated(KEY).any():
            raise ValueError("Duplicate")
        print(
            df.groupby("source").size().to_dict(),
            len(df),
            df.key.nunique(),
            df.family.nunique(),
        )
    if set(train.family) & set(y.family):
        raise ValueError("Overlapping family")
    for df in [train, y]:
        df["warning"] = df.ptc.lt(80).astype(int)
    output("development.csv", train[meta + ["warning", "ptc"]], check)
    output("holdout.csv", y[meta], check)
    output(
        "answers.csv",
        y[KEY + ["warning", "ptc", "net", "n_ptc", "lung_ptc", "bone_ptc"]],
        check,
    )
    output("ctrp_material.csv", ct[ct.key.isin(x.key)], check)
    link = read(nci / "matched.csv")
    output("nci_material.csv", link[link.key.isin(x.key)], check)
    print(
        "Training warnings",
        train.groupby("source").warning.sum().to_dict(),
        train[train.warning == 1].key.nunique(),
    )
    print("Study", hashlib.sha256(Path("answers.csv").read_bytes()).hexdigest())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ["nci", "files", "cache"]:
        p.add_argument(k, type=Path)
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    run(a.nci, a.files, a.cache, a.check)
