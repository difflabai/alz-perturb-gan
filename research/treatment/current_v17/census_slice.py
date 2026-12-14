"""Collect a fixed, bounded public human neuronal slice. Store donor identifiers only locally."""

import argparse
import hashlib
import json
from pathlib import Path

import cellxgene_census as api
import numpy as np
from scipy.sparse import csr_matrix

RELEASE = "2025-11-17"
DATASET = "37a17b78-4864-4a42-b67b-31c00962795a"
CELL = "CL:4030059"
GROUPS = {"normal": "control", "dementia || Alzheimer disease": "Alzheimer"}
CAP = 64
MINIMUM = 20
SEED = 12
COLUMNS = [
    "soma_joinid",
    "dataset_id",
    "donor_id",
    "disease",
    "cell_type",
    "is_primary_data",
    "sex",
    "tissue",
    "development_stage",
]
QUERY = f"dataset_id == '{DATASET}' and cell_type_ontology_term_id == '{CELL}' and disease in {list(GROUPS)!r}"


def extract(out):
    out.mkdir(exist_ok=True, parents=True)
    with api.open_soma(census_version=RELEASE) as census:
        ds = (
            census["census_info"]["datasets"]
            .read(value_filter=f"dataset_id == '{DATASET}'")
            .concat()
            .to_pandas()
            .iloc[0]
        )
        obs = api.get_obs(
            census, "homo_sapiens", value_filter=QUERY, column_names=COLUMNS
        )
        obs = obs[
            (obs.is_primary_data) & (obs.donor_id.notna()) & (obs.donor_id != "unknown")
        ]
        obs = obs.sort_values("soma_joinid")
        assert obs.groupby("donor_id", observed=True).disease.nunique().max() == 1
        rng = np.random.default_rng(SEED)
        chosen = []
        for _, donor in obs.groupby("donor_id", sort=True, observed=True):
            ids = donor.soma_joinid.to_numpy()
            if len(ids) < MINIMUM:
                continue
            chosen.extend(
                rng.choice(ids, CAP, replace=False) if len(ids) > CAP else ids
            )
        selected = np.sort(np.array(chosen, dtype=np.int64))
        print("Fetching", len(selected), "observations", flush=True)
        presence = census["census_data"]["homo_sapiens"].ms["RNA"][
            "feature_dataset_presence_matrix"
        ]
        genes = np.sort(
            presence.read(([int(ds.soma_joinid)],))
            .tables()
            .concat()["soma_dim_1"]
            .to_numpy()
        )
        matrix = api.get_anndata(
            census,
            "homo_sapiens",
            obs_coords=selected,
            X_name="raw",
            obs_column_names=COLUMNS,
            var_column_names=["soma_joinid", "feature_id", "feature_name"],
        )
        matrix = matrix[:, np.isin(matrix.var.soma_joinid.to_numpy(), genes)].copy()
    matrix.X = csr_matrix(matrix.X)
    matrix.obs["diagnosis"] = matrix.obs.disease.map(GROUPS).astype(str)
    matrix.var_names = matrix.var.feature_id.astype(str)
    assert len(matrix) == len(selected) and matrix.var_names.is_unique
    assert np.array_equal(np.sort(matrix.obs.soma_joinid.to_numpy()), selected)
    grouped = matrix.obs.groupby("diagnosis", observed=True).donor_id.agg(
        ["size", "nunique"]
    )
    path = out / "psychad-neurons.h5ad"
    temp = out / "partial-neurons.h5ad"
    matrix.write_h5ad(temp, compression="gzip", compression_opts=1)
    temp.replace(path)
    with path.open("rb") as f:
        file_hash = hashlib.file_digest(f, "sha256").hexdigest()
    manifest = {
        "collection": str(ds.citation),
        "release": RELEASE,
        "dataset_id": DATASET,
        "dataset_version_id": str(ds.dataset_version_id),
        "query": QUERY,
        "min_nuclei": MINIMUM,
        "cap": CAP,
        "seed": SEED,
        "groups": grouped.to_dict(orient="index"),
        "shape": list(matrix.shape),
        "sha256": file_hash,
        "selection_sha256": hashlib.sha256(selected.tobytes()).hexdigest(),
    }
    text = json.dumps(manifest, indent=2) + "\n"
    path.with_suffix(".json").write_text(text)
    print(text)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    extract(p.parse_args().output)
