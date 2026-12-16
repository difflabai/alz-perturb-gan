"""Extend the family check to all 593 listed parent drugs, including those without model states."""

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import rdBase
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from recover_nci import BASE, roster

sys.path.insert(0, str(BASE / "mechanisms"))
import enrol


def folders():
    return {
        d: Path(os.environ[e]) / "research/treatment"
        for d, e in zip(
            ("copd", "osteo", "alz"), ("LUNG", "BONE", "NEURON"), strict=True
        )
    }


def families():
    z = roster()
    expanded = []
    for root in folders().values():
        f = pd.read_csv(root / "extended/enrolled.csv", keep_default_na=False)
        expanded.append(
            f.loc[f.group.isin(["original", "added"]), ["key", "name", "inchikey"]]
        )
    additional = pd.concat(expanded).drop_duplicates("key")
    extra = additional[~additional.key.isin(z.key)].assign(
        role="no features", site="", sites=""
    )
    assert len(extra) == 77 and len(additional) == 593
    q = pd.concat([z, extra], ignore_index=True)
    q["family"] = q.family.fillna(q.key)
    reg = pd.read_parquet(
        Path(os.environ["TARGETS"]) / "drug_molecule",
        columns=["id", "canonicalSmiles", "inchiKey"],
    )
    q = q.merge(reg, left_on="key", right_on="id", validate="1:1", how="left")
    if not q.inchiKey.eq(q.inchikey).all() or not q.inchiKey.is_unique:
        raise ValueError("Wrong parent")
    with rdBase.BlockLogs():
        q["parent"] = q.canonicalSmiles.map(enrol.parent_structure)
        ok = q.parent.ne("")
        q.loc[ok, "direct_cluster"] = enrol.component_labels(q.loc[ok, "parent"])
    if not ok.all():
        raise ValueError("Unresolved reserved parent")
    # Join any earlier links (including ones through an intermediate omitted here) and all added parents.
    left = np.tile(q.index.to_numpy(), 2)
    right = np.hstack(
        [
            q.groupby(k).key.transform(lambda a: a.index[0]).to_numpy()
            for k in ("direct_cluster", "family")
        ]
    )
    graph = coo_matrix((np.ones(len(left)), (left, right)), shape=(len(q), len(q)))
    q["old_family"] = q.family
    q["family"] = q.groupby(
        connected_components(graph, directed=False)[1]
    ).key.transform("min")
    q["previous_role"] = q.role
    held = q.role.isin(["listed", "no features"])
    q.loc[~held & q.family.isin(q[held].family), "role"] = "related"
    if set(q[q.role.eq("development")].family) & set(q[held].family):
        raise ValueError("family split")
    return (
        q[
            [
                "key",
                "name",
                "inchikey",
                "role",
                "family",
                "previous_role",
                "old_family",
                "site",
                "sites",
            ]
        ]
        .sort_values("key")
        .reset_index(drop=True)
    )


if __name__ == "__main__":
    f = families()
    print(f.groupby(["previous_role", "role"]).size())
    print(f.groupby("role").family.nunique())
    f.to_csv("families.csv", index=False)
