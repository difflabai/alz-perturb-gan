"""Build donor pseudobulks and held-out case prompts without exporting donor records."""

import argparse
import hashlib
import json
from functools import lru_cache
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.model_selection import StratifiedKFold

from projection import reduced

HERE = Path(__file__).resolve().parent


def categorical(group):
    if isinstance(group, h5py.Dataset):
        return group.asstr()[:]
    codes = group["codes"][:].astype(int)
    assert (codes >= 0).all()
    return group["categories"].asstr()[:][codes]


@lru_cache(maxsize=1)
def donors(folder):
    # File layout and compression can differ. Validate the selected cells and the
    # reconstructed counts, codes and gene order rather than the HDF5 container.
    path = folder / "psychad-neurons.h5ad"
    with h5py.File(path) as f:
        x = f["X"]
        matrix = sparse.csr_matrix(
            (x["data"][:], x["indices"][:], x["indptr"][:]), shape=x.attrs["shape"]
        )
        ids = categorical(f["obs/donor_id"])
        status = categorical(f["obs/diagnosis"])
        sex = categorical(f["obs/sex"])
        genes = categorical(f["var/feature_name"])
        selected = f["obs/soma_joinid"][:].astype(np.int64)
        assert set(categorical(f["obs/cell_type"])) == {
            "L2/3 intratelencephalic projecting glutamatergic neuron"
        }
    assert len(np.unique(selected)) == len(ids) == 32860
    assert set(status) == {"control", "Alzheimer"}
    names, first, indices, counts = np.unique(
        ids, return_index=True, return_inverse=True, return_counts=True
    )
    assert len(names) == 540 and min(counts) >= 20 and max(counts) <= 64
    assert (status[first][indices] == status).all() and (
        sex[first][indices] == sex
    ).all()
    group = sparse.csr_matrix(
        (np.ones(len(ids)), (indices, np.arange(len(ids)))),
        shape=(len(names), len(ids)),
    )
    totals = group @ matrix
    assert np.all(totals.sum(axis=1) > 0)
    expression = np.log1p(
        totals.multiply(10000 / np.asarray(totals.sum(axis=1))).toarray()
    )
    frame = pd.DataFrame(expression, columns=genes).T.groupby(level=0).mean().T
    labels = (status[first] == "Alzheimer").astype(int)
    assert np.bincount(labels).tolist() == [246, 294]
    fingerprint = hashlib.sha256()
    for field in (
        np.sort(selected),
        labels,
        np.asarray(sex[first], dtype=str),
        np.asarray(frame.columns, dtype=str),
        np.ascontiguousarray(totals.toarray()),
    ):
        fingerprint.update(field.tobytes())
    receipt = {
        "nuclei": len(ids),
        "donors": len(names),
        "controls": int(sum(labels == 0)),
        "cases": int(sum(labels == 1)),
        "selection_sha256": hashlib.sha256(np.sort(selected).tobytes()).hexdigest(),
        "data_sha256": fingerprint.hexdigest(),
    }
    if (HERE / "receipt.json").exists() and receipt != json.loads(
        (HERE / "receipt.json").read_text()
    ):
        raise ValueError("Input records differ from the frozen neuron dataset")
    return frame, labels, sex[first], receipt


def folds(folder):
    x, y, sex, _ = donors(folder)
    index = np.arange(len(x))
    strata = [f"{label}_{s}" for label, s in zip(y, sex, strict=True)]
    cv = StratifiedKFold(3, shuffle=True, random_state=20261212)
    for k, (train, test) in enumerate(cv.split(index, strata)):
        yield f"fold{k}", train, test


def spaces(folder):
    x, y, _, _ = donors(folder)
    for name, train, test in folds(folder):
        yield reduced(name, x, y, np.arange(len(y)), train, test)[0]


def external(folder, space):
    # The new cohort provides a within-study held-donor audit only.
    return []


def profiles(folder):
    x, y, _, meta = donors(folder)
    prompts = {}
    reference = {}
    rows = []
    for name, train, test in folds(folder):
        prompts[name] = x.iloc[test[y[test] == 1]].mean()
        reference[name] = (
            x.iloc[train[y[train] == 1]].mean() - x.iloc[train[y[train] == 0]].mean()
        )
        rows.append(
            {
                "fold": name,
                "training_cases": int(y[train].sum()),
                "training_controls": int((1 - y[train]).sum()),
                "held_cases": int(y[test].sum()),
                "held_controls": int((1 - y[test]).sum()),
            }
        )
    return meta, {
        "profiles.csv.gz": pd.DataFrame(prompts).rename_axis("gene").reset_index(),
        "mean_differences.csv.gz": pd.DataFrame(reference)
        .rename_axis("gene")
        .reset_index(),
        "splits.csv": pd.DataFrame(rows),
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("data", type=Path)
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args()
    receipt, tables = profiles(args.data)
    if args.write:
        (HERE / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    else:
        assert receipt == json.loads((HERE / "receipt.json").read_text())
    for filename, table in tables.items():
        dest = HERE / filename
        if args.write:
            gz = {"method": "gzip", "mtime": 0} if filename.endswith(".gz") else None
            table.to_csv(dest, index=False, float_format="%.10g", compression=gz)
        else:
            pd.testing.assert_frame_equal(
                table, pd.read_csv(dest), rtol=1e-6, atol=1e-7
            )
        print(filename, table.shape)
