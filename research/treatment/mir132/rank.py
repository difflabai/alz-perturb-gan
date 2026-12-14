"""Freeze the ten picks per rule using the assay model and the structure registry alone."""

import argparse
import sys

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs
from sklearn.linear_model import Ridge

from registry import ASSAY, HERE

# The archived assay scripts are standalone modules.
sys.path.insert(0, str(ASSAY))
from predict import predict
from structures import FINGERPRINT, parent_structure, structure_groups
from train import margin

K = 10
NOVEL = ["network", "precedent", "five_neighbors", "ridge"]
REPEAT = ["held_network", "measured", "held_neighbor", "held_ridge"]


def features(parents):
    molecules = [Chem.MolFromSmiles(q) for q in parents]
    fps = [FINGERPRINT.GetFingerprint(m) for m in molecules]
    x = np.stack([FINGERPRINT.GetFingerprintAsNumPy(m) for m in molecules]).astype(
        float
    )
    return x, fps


def replay(query, train):
    x, reference = features(train.parent)
    test, fps = features(query.parent)
    sim = np.array([DataStructs.BulkTanimotoSimilarity(f, reference) for f in fps])
    observed = np.minimum(-2 - train.worst_tau, train.worst_viability + 1).to_numpy()
    neighbors = np.argsort(-sim, kind="stable", axis=1)[:, :5]
    chem = Ridge(alpha=1).fit(x, train[["worst_tau", "worst_viability"]]).predict(test)
    ensemble = predict(ASSAY / "results/network.npz", query.smiles)
    assert np.isfinite(ensemble).all()
    query["pred_worst_tau"] = ensemble[:, 2]
    query["pred_worst_atp"] = ensemble[:, 3]
    query["network"] = margin(ensemble)
    query["precedent"] = sim[:, train.hit.to_numpy()].max(axis=1)
    query["five_neighbors"] = observed[neighbors].mean(axis=1)
    query["ridge"] = np.minimum(-2 - chem[:, 0], 1 + chem[:, 1])
    query["nearest_sim"] = sim.max(axis=1)
    query["nearest_name"] = train.name.to_numpy()[neighbors[:, 0]]
    return query


def rank(df, methods, subset, eligible_only):
    if eligible_only:
        df = df[df.status.eq("eligible")]
    out = []
    for method in methods:
        ordered = df.sort_values([method, "code"], ascending=[False, True])
        assert ordered[method].notna().all() and len(ordered) >= K
        for pos, r in enumerate(ordered.head(K).itertuples(), 1):
            out.append(
                {
                    "comparison": subset,
                    "primary": eligible_only,
                    "method": method,
                    "rank": pos,
                    "code": r.code,
                    "drug": r.drug,
                    "score": getattr(r, method),
                }
            )
    return out


def tables():
    raw = pd.read_csv(HERE / "registry.csv", dtype=str, keep_default_na=False)
    lookup = raw[raw.status.isin(["known example", "eligible"])].copy()
    assert lookup.connectivity.is_unique and lookup.code.is_unique
    for r in lookup.itertuples():
        assert Chem.MolToInchiKey(Chem.MolFromSmiles(r.smiles)) == r.inchikey
        assert parent_structure(r.smiles) == r.parent
        assert Chem.MolToInchiKey(Chem.MolFromSmiles(r.parent))[:14] == r.connectivity
    training = pd.read_csv(ASSAY / "results/held_out_predictions.csv")
    assert training.parent.is_unique and training.hit.dtype == bool
    seen = {Chem.MolToInchiKey(Chem.MolFromSmiles(p))[:14] for p in training.parent}
    base = lookup[
        ["code", "batch", "drug", "status", "smiles", "parent", "connectivity"]
    ].copy()
    query = base[~base.connectivity.isin(seen)].copy()
    assert not seen.intersection(query.connectivity)
    query = replay(query, training)
    query["family"] = structure_groups(query.parent.to_list())[2]
    overlap = base.merge(
        training[
            [
                "parent",
                "group",
                "network",
                "neighbor",
                "ridge",
                "worst_tau",
                "worst_viability",
                "hit",
            ]
        ],
        on="parent",
        validate="one_to_one",
    ).rename(
        columns={
            "group": "family",
            "network": "held_network",
            "neighbor": "held_neighbor",
            "ridge": "held_ridge",
        }
    )
    overlap["measured"] = np.minimum(
        -2 - overlap.worst_tau, overlap.worst_viability + 1
    )
    assert not set(overlap.code).intersection(query.code)
    unmatched = base[~base.code.isin(set(query.code) | set(overlap.code))]
    assert unmatched.connectivity.isin(seen).all()
    picks = []
    for subset, methods, table in (
        ("new_connectivity", NOVEL, query),
        ("exact_tau_overlap", REPEAT, overlap),
    ):
        for primary in [True, False]:
            picks.extend(rank(table, methods, subset, primary))
    return {
        "novel": query.drop(columns=["smiles", "parent"]).reset_index(drop=True),
        "overlap": overlap.drop(columns=["smiles", "parent"]).reset_index(drop=True),
        "isomer_only": unmatched[["code", "drug", "connectivity"]].reset_index(
            drop=True
        ),
        "picks": pd.DataFrame(picks),
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args()
    for name, df in tables().items():
        dest = HERE / (name + ".csv")
        if args.write:
            df.to_csv(dest, index=False, float_format="%.10g")
        else:
            pd.testing.assert_frame_equal(
                df, pd.read_csv(dest), check_dtype=False, rtol=1e-6, atol=1e-7
            )
        print(name, len(df))
