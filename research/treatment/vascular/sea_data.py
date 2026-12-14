"""Collect public SEA-AD sources and collapse each cell type to one row per person."""

import argparse
import hashlib
import shutil
import urllib.request
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from scipy import sparse

from anticipate import PANEL
from vascular_model import HERE, JOIN, TRANSPORT, save

FIELDS = ["donor_id", "ADNC", "Age at death", "Cognitive status", "PMI", "sex"]
REGIONS = ("DLPFC", "MTG")
SUBSETS = ("Microglia-PVM", "Endothelial")


def get_data(folder, fetch=False):
    sources = pd.read_csv(HERE / "sea_sources.csv")
    if sources.file.duplicated().any() or len(sources) != 6:
        raise ValueError("Unexpected sources")
    for row in sources.itertuples():
        path = folder / row.file

        def check(p, row=row):
            with p.open("rb") as f:
                if hashlib.file_digest(f, "sha256").hexdigest() != row.sha256:
                    raise ValueError("Different file " + row.file)

        if fetch and not path.exists():
            folder.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(path.suffix + ".partial")
            with (
                urllib.request.urlopen(row.url, timeout=120) as src,
                tmp.open("wb") as out,
            ):
                shutil.copyfileobj(src, out)
            check(tmp)
            tmp.replace(path)
        else:
            check(path)


def read_values(field):
    if isinstance(field, h5py.Dataset):
        return field.asstr()[:] if field.dtype.kind == "O" else field[:]
    cat = read_values(field["categories"])
    index = field["codes"][:].astype(int)
    if min(index) < 0 or max(index) >= len(cat):
        raise ValueError("Missing metadata")
    return cat[index]


def donor_rows(meta):
    eligible = (meta["Neurotypical reference"] == "False") & (meta.assay == "10x 3' v3")
    d = meta.loc[eligible, FIELDS]
    names = d.drop_duplicates().set_index("donor_id").sort_index()
    if not names.index.is_unique or "Reference" in names["Cognitive status"].values:
        raise ValueError("Inconsistent donor fields")
    n = d.donor_id.value_counts().loc[names.index]
    keep = n[n >= 20]
    return (
        names.loc[keep.index],
        keep.to_numpy(),
        eligible & meta.donor_id.isin(keep.index),
    )


def bulk(folder, region, cell, cohort):
    src = folder / (cell + "-" + region + ".h5ad")
    with h5py.File(src) as f:
        meta = pd.DataFrame(
            {
                k: read_values(f["obs/" + k])
                for k in FIELDS + ["Neurotypical reference", "assay"]
            }
        )
        donors, n, keep = donor_rows(meta)
        official = cohort.loc[donors.index]
        if not (
            official.Sex.str.lower().equals(donors.sex)
            and official["Cognitive Status"].equals(donors["Cognitive status"])
        ):
            raise ValueError("Donor metadata mismatch")
        ind = np.flatnonzero(keep)
        donor = donors.index.get_indexer(meta.donor_id.iloc[ind])
        if min(donor) < 0 or not np.array_equal(np.bincount(donor), n):
            raise ValueError("Inconsistent nuclear assignment")
        names = read_values(f["raw/var/feature_name"])
        a = f["raw/X"]
        if tuple(a.attrs["shape"]) != (len(meta), len(names)):
            raise ValueError("Unexpected count matrix")
        # Process bounded chunks to avoid holding the whole sparse matrix twice.
        totals = np.zeros((len(donors), len(names)), dtype=float)
        ptr = a["indptr"][:].astype(np.int64)
        for start in range(0, len(meta), 2048):
            end = min(start + 2048, len(meta))
            section = slice(ptr[start], ptr[end])
            data = a["data"][section]
            if (
                not np.isfinite(data).all()
                or min(data) < 0
                or not np.equal(data, np.floor(data)).all()
            ):
                raise ValueError("Expected unscaled counts")
            obs = sparse.csr_matrix(
                (data, a["indices"][section], ptr[start : end + 1] - ptr[start]),
                shape=(end - start, len(names)),
            )
            selection = (ind >= start) & (ind < end)
            if selection.any():
                assignment = sparse.csr_matrix(
                    (
                        np.ones(selection.sum()),
                        (donor[selection], ind[selection] - start),
                    ),
                    shape=(len(n), end - start),
                )
                totals += (assignment @ obs).toarray()
    library = totals.sum(1)
    if library.min() <= 0:
        raise ValueError("Empty library")
    genes = PANEL if cell == SUBSETS[0] else JOIN + TRANSPORT
    chosen = np.isin(names, genes)
    values = np.log1p(totals[:, chosen] * (10000 / library[:, None]))
    x = (
        pd.DataFrame(values, index=donors.index, columns=names[chosen])
        .T.groupby(level=0)
        .mean()
        .T.loc[:, genes]
    )
    donors["n"] = n
    donors["depth"] = library
    donors["case"] = donors["Cognitive status"].map({"Dementia": 1, "No dementia": 0})
    if donors.isna().any().any() or not np.isfinite(x.to_numpy()).all():
        raise ValueError("Incomplete sample")
    return donors, x


def study(folder, write=False):
    cohort = pd.read_excel(
        folder / "cohort.xlsx", usecols=["Donor ID", "Sex", "Cognitive Status"]
    ).set_index("Donor ID", verify_integrity=True)
    cohorts = {}
    summary = []
    for region in REGIONS:
        cohorts[region] = {}
        for cell in SUBSETS:
            meta, x = bulk(folder, region, cell, cohort)
            cohorts[region][cell] = meta, x
            summary.append(
                {
                    "region": region,
                    "cell": cell,
                    "people": len(meta),
                    "dementia": int(meta.case.sum()),
                    "nuclei": int(meta.n.sum()),
                }
            )
        a, b = (cohorts[region][k][0] for k in SUBSETS)
        ids = a.index.intersection(b.index)
        if not a.loc[ids, FIELDS[1:]].equals(b.loc[ids, FIELDS[1:]]):
            raise ValueError("Mismatch across cell types")
    for k in SUBSETS:
        a, b = (cohorts[r][k][0] for r in REGIONS)
        ids = a.index.intersection(b.index)
        if not a.loc[ids, FIELDS[1:]].equals(b.loc[ids, FIELDS[1:]]):
            raise ValueError("Mismatch across regions")
        summary.append(
            {
                "region": "both",
                "cell": k,
                "people": len(ids),
                "dementia": int(a.loc[ids, "case"].sum()),
                "nuclei": int(a.loc[ids, "n"].sum() + b.loc[ids, "n"].sum()),
            }
        )
    table = pd.DataFrame(summary)
    save("sea_counts.csv", table, write)
    print(table.to_string(index=False))
    return cohorts


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--fetch", action="store_true")
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    get_data(args.folder, args.fetch)
    study(args.folder, args.write)
