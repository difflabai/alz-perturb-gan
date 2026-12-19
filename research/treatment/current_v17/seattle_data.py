"""Reconcile the Seattle L2/3 view against the collection's primary cells and clinical data."""

import argparse
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

from v17 import HERE

SEA = "https://datasets.cellxgene.cziscience.com/"
VIEW = SEA + "b499a696-c78d-45c0-a1a9-c35e4d28970d.h5ad"
PRIMARY = SEA + "dad4819b-4c14-439c-b32a-2c8d68bd22e1.h5ad"
SHA = "b9d0285c9f08ae7f94c0f91ee3374db4ac86b25a56687c5c013497c9a50eab0a"
REGION = "dorsolateral prefrontal cortex"
CELL = "L2/3 IT"
ASSAY = "10x 3' v3"
META = [
    "Subclass",
    "is_primary_data",
    "donor_id",
    "sex",
    "assay",
    "tissue",
    "Neurotypical reference",
    "Cognitive status",
    "ADNC",
    "Number of UMIs",
    "Genes detected",
]
PANEL = "l23-dlpfc.h5ad"
CHECK = "primary.parquet"
GROUPS = ["consensus", "pathology", "age 80+"]
ROOT = HERE / "seattle"
N = 341960
COHORT = (
    pd.read_csv(HERE.parent / "vascular/sea_sources.csv")
    .set_index("file")
    .loc["cohort.xlsx"]
)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def values(field):
    if isinstance(field, h5py.Dataset):
        return field.asstr()[:] if field.dtype.kind == "O" else field[:]
    idx = field["codes"][:]
    categories = values(field["categories"])
    if idx.min() < 0 or idx.max() >= len(categories):
        raise ValueError("Missing category")
    return categories[idx]


def metadata(f):
    group = f["obs"]
    if group.attrs["_index"] != "exp_component_name":
        raise ValueError("Changed cell names")
    mask = values(group["Subclass"]) == CELL
    t = pd.DataFrame({k: values(group[k])[mask] for k in META})
    idx = values(group[group.attrs["_index"]])[mask]
    t.index = pd.Index(idx, name="experiment")
    if (
        len(t) != N
        or not t.index.is_unique
        or t.isna().any().any()
        or not t.tissue.eq(REGION).all()
    ):
        raise ValueError("Missing or unexpected neurons")
    return t


def primary(folder):
    import fsspec

    path = folder / CHECK
    if path.exists():
        raise FileExistsError("Use a new folder for an independent retrieval")
    with (
        fsspec.open(
            PRIMARY, "rb", block_size=4 << 20, cache_type="blockcache"
        ) as source,
        h5py.File(source) as f,
    ):
        if source.size != 53188090698 or len(f["obs/Subclass/codes"]) != 1395601:
            raise ValueError("Wrong whole taxonomy release")
        print("Acquiring primary cell metadata", flush=True)
        t = metadata(f)
        if not t.is_primary_data.all():
            raise ValueError("Expected primary observations")
        t.to_parquet(path)
        print(len(t), "canonical records", flush=True)


PRIMARY_SHA = "15a7af392d5b15a9b508895aa1d3bec0052f9f424ccbc6f7f5eb5f579c9ac859"
AD = "Consensus Clinical Dx (choice=Alzheimers disease)"
CONTROL = "Consensus Clinical Dx (choice=Control)"


def reconcile(view, main):
    if (
        not view.index.is_unique
        or not main.index.is_unique
        or len(view) != len(main)
        or not view.index.isin(main.index).all()
        or main.isna().any().any()
        or not main.is_primary_data.all()
        or not view.Subclass.eq(CELL).all()
    ):
        raise ValueError("Wrong cell source")
    fields = [k for k in META if k != "is_primary_data"]
    if not view[fields].equals(main.loc[view.index, fields]):
        raise ValueError("Metadata disagree")
    chosen = view.assay.eq(ASSAY) & view["Neurotypical reference"].eq("False")
    return view[chosen].assign(position=np.flatnonzero(chosen.to_numpy()))


def selection(rows):
    rng = np.random.default_rng(12)
    selected = []
    for donor, g in rows.groupby("donor_id", sort=True):
        if len(g) < 20:
            continue
        a = g.position.to_numpy()
        if len(a) > 64:
            a = rng.choice(a, 64, replace=False)
        selected.extend((i, donor) for i in a)
    t = pd.DataFrame(selected, columns=["position", "donor"])
    if not t.position.is_unique:
        raise ValueError("Reused nucleus")
    return t.sort_values("position", ignore_index=True)


def groups(sheet, met):
    cols = ["donor_id", "Cognitive status", "sex", "ADNC"]
    q = met[cols].drop_duplicates().set_index("donor_id").sort_index()
    if (
        not q.index.is_unique
        or not sheet.index.is_unique
        or not q.index.isin(sheet.index).all()
    ):
        raise ValueError("Cohort linkage failed")
    a = sheet.loc[q.index]
    if (
        not a.Sex.str.lower().equals(q.sex)
        or not a["Cognitive Status"].equals(q["Cognitive status"])
        or not a["Overall AD neuropathological Change"].equals(q.ADNC)
        or not a[[AD, CONTROL]].isin(["Checked", "Unchecked"]).all().all()
        or a["Age at Death"].isna().any()
        or not q.sex.isin(["female", "male"]).all()
    ):
        raise ValueError("Inconsistent clinical data")
    if (a[AD].eq("Checked") & a[CONTROL].eq("Checked")).any():
        raise ValueError("Conflicting clinical assignments")
    cases = a[AD].eq("Checked") & a["Cognitive Status"].eq("Dementia")
    controls = a[CONTROL].eq("Checked") & a["Cognitive Status"].eq("No dementia")
    base = cases | controls
    pathology = (cases & q.ADNC.eq("High")) | (
        controls & q.ADNC.isin(["Low", "Not AD"])
    )
    older = base & a["Age at Death"].ge(80)
    return pd.DataFrame(
        {
            "label": np.select([cases, controls], [1, 0], default=-1),
            "sex": q.sex,
            "age": a["Age at Death"],
            "consensus": base,
            "pathology": pathology,
            "age 80+": older,
        },
        index=q.index,
    )


def read_metadata(folder):
    if digest(folder / PANEL) != SHA or digest(folder / "cohort.xlsx") != COHORT.sha256:
        raise ValueError("Unexpected source hash")
    main = pd.read_parquet(folder / CHECK)
    if (
        hashlib.sha256(
            pd.util.hash_pandas_object(main, index=True).to_numpy().tobytes()
        ).hexdigest()
        != PRIMARY_SHA
    ):
        raise ValueError("Wrong primary observations")
    with h5py.File(folder / PANEL) as f:
        t = metadata(f)
        if len(t) != len(f["obs/is_primary_data"]) or t.is_primary_data.any():
            raise ValueError("Expected the separate subclass view")
        rows = reconcile(t, main)
        selected = selection(rows)
        frame = rows[rows.donor_id.isin(selected.donor)]
        sheet = pd.read_excel(folder / "cohort.xlsx").set_index("Donor ID")
        roster = groups(sheet, frame)
        if not selected.donor.equals(
            t.donor_id.iloc[selected.position].reset_index(drop=True)
        ):
            raise ValueError("Mismatched person")
    return t, rows, roster, selected


def sum_counts(f, selected, donors):
    # Each selected nucleus is counted once. Avoid materializing the full
    # 341,960 by 35,483 matrix. H5AD stores the observed counts by row.
    raw = f["raw/X"]
    features = values(f["raw/var/feature_name"])
    if (
        tuple(raw.attrs["shape"]) != (N, len(features))
        or raw.attrs["encoding-type"] != "csr_matrix"
    ):
        raise ValueError("Expected unscaled CSR matrix")
    row = raw["indptr"][:].astype(np.int64)
    if (
        len(row) != N + 1
        or row[0] != 0
        or (np.diff(row) < 0).any()
        or row[-1] != len(raw["data"])
        or len(raw["indices"]) != row[-1]
    ):
        raise ValueError("Invalid sparse index")
    out = np.zeros((len(donors), len(features)), dtype=np.float64)
    ids = donors.get_indexer(selected.donor)
    if (ids < 0).any() or not set(ids) == set(range(len(donors))):
        raise ValueError("Unassigned observation")
    for i, j in zip(selected.position, ids, strict=True):
        a = slice(row[i], row[i + 1])
        data = raw["data"][a]
        cols = raw["indices"][a]
        if (
            not len(data)
            or not np.isfinite(data).all()
            or data.min() < 0
            or not np.array_equal(np.floor(data), data)
            or cols.min() < 0
            or cols.max() >= len(features)
        ):
            raise ValueError("Invalid observed counts")
        np.add.at(out[j], cols, data)
    if out.sum(axis=1).min() <= 0:
        raise ValueError("Empty library")
    return out, features


def pseudobulk(total, features, donors):
    if (
        total.shape != (len(donors), len(features))
        or not np.isfinite(total).all()
        or total.sum(axis=1).min() <= 0
        or total.min() < 0
    ):
        raise ValueError("Invalid counts")
    # Preserve the training transformation, including duplicate symbols.
    norm = np.log1p(total * (10000 / total.sum(axis=1))[:, None])
    return (
        pd.DataFrame(norm, index=donors, columns=features).T.groupby(level=0).mean().T
    )


def prepare(folder, check=False):
    t, rows, roster, selected = read_metadata(folder)
    with h5py.File(folder / PANEL) as f:
        raw, features = sum_counts(f, selected, roster.index)
    matrix = pseudobulk(raw, features, roster.index)
    receipt = {
        "source": VIEW,
        "primary_source": PRIMARY,
        "sha256": SHA,
        "primary_table_sha256": PRIMARY_SHA,
        "workbook": COHORT.url,
        "workbook_sha256": COHORT.sha256,
        "view_rows": len(t),
        "matched_primary": len(t),
        "secondary_duplicates_counted": 0,
        "filtered_nuclei": len(rows),
        "filtered_donors": int(rows.donor_id.nunique()),
        "min_nuclei": 20,
        "cap": 64,
        "nuclei": len(selected),
        "eligible_donors": len(roster),
        "columns": len(features),
        "symbols": matrix.shape[1],
        "selection_sha256": hashlib.sha256(
            selected.position.to_numpy(dtype="<i8").tobytes()
        ).hexdigest(),
        "counts_sha256": hashlib.sha256(raw.astype("<f8").tobytes()).hexdigest(),
        "panels": {
            s: {
                "controls": int((roster[s] & roster.label.eq(0)).sum()),
                "cases": int((roster[s] & roster.label.eq(1)).sum()),
            }
            for s in GROUPS
        },
    }
    path = ROOT / "receipt.json"
    if check:
        if receipt != json.loads(path.read_text()):
            raise ValueError("Changed Seattle observations")
    else:
        ROOT.mkdir(exist_ok=True)
        path.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    print(receipt["nuclei"], receipt["eligible_donors"], receipt["panels"], flush=True)
    return matrix, roster


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("--primary", action="store_true")
    cli.add_argument("--check", action="store_true")
    cli.add_argument("--fetch", action="store_true")
    a = cli.parse_args()
    if a.folder.resolve().is_relative_to(HERE.parents[2]):
        cli.error("Keep external source data outside the checkout")
    if a.fetch:
        import shutil
        import urllib.request

        a.folder.mkdir(parents=True, exist_ok=True)
        for name, link, sha in [
            (PANEL, VIEW, SHA),
            ("cohort.xlsx", COHORT.url, COHORT.sha256),
        ]:
            path = a.folder / name
            if path.exists():
                if digest(path) != sha:
                    raise ValueError("Source mismatch")
                continue
            tmp = path.with_suffix(".part")
            with (
                urllib.request.urlopen(link, timeout=120) as source,
                tmp.open("xb") as target,
            ):
                shutil.copyfileobj(source, target)
            if digest(tmp) != sha:
                raise ValueError("Source mismatch")
            tmp.replace(path)
    if a.primary:
        primary(a.folder)
    if not (a.primary or a.fetch):
        prepare(a.folder, a.check)
