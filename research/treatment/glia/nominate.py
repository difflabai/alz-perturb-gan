"""Rank the first biological repeat, including direct and archived rules."""

import argparse
import hashlib
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator
from scipy.linalg import solve
from scipy.sparse.csgraph import connected_components

from plates import (
    ASSAY,
    MINIMUM,
    NAMES,
    POS,
    outcome,
    plate_effects,
    registry,
    verify,
    wells,
)

RULES = ["direct", "minimum", "tau_atp", "p38", "chem", "target", "mixed"]
SEED = 12122026


def similarity(drugs):
    factory = rdFingerprintGenerator.GetMorganGenerator(
        radius=2, fpSize=2048, includeChirality=True
    )
    fp = [factory.GetFingerprint(Chem.MolFromSmiles(p)) for p in drugs.parent]
    chem = np.array([DataStructs.BulkTanimotoSimilarity(x, fp) for x in fp])
    target = drugs.targets.str.get_dummies(sep="|").to_numpy(float)
    assert target.sum(axis=1).min() > 0
    inter = target @ target.T
    diag = np.diag(inter)
    common = inter / (diag[:, None] + diag[None, :] - inter)
    return {"chem": chem, "target": common, "mixed": (chem + common) / 2}


def tau(drugs):
    # plates adds the archived drug screen directory to the import path.
    from predict import predict
    from train import margin

    archive = pd.read_csv(ASSAY / "results/held_out_predictions.csv").set_index(
        "parent"
    )
    test = drugs[drugs.tau_set.eq("new")]
    assert not set(test.parent).intersection(archive.index)
    value = margin(predict(ASSAY / "results/network.npz", test.smiles))
    score = pd.Series(value, index=test.index, dtype=float)
    held = drugs[drugs.tau_set.eq("held family")]
    score = pd.concat([score, held.parent.map(archive.network)])
    return score.reindex(drugs.index)


def smooth(kernel, values):
    mu = values.mean(axis=0)
    return mu + kernel @ solve(
        kernel + np.eye(len(kernel)), values - mu, assume_a="pos"
    )


def subsets(scores):
    return {
        "all": scores,
        "oral": scores[scores.oral_match.ne("")],
        "new": scores[scores.tau_set.eq("new")],
        "other": scores[~scores.known],
    }


def shortlist(tab):
    picks = []
    for label, scope in subsets(tab).items():
        assert scope.index.is_monotonic_increasing and len(scope) >= 5
        for rule in RULES:
            chosen = scope.sort_values(rule, ascending=False, kind="stable").head(5)
            for rank, (code, drug) in enumerate(chosen.iterrows(), 1):
                picks.append(
                    {
                        "panel": label,
                        "method": rule,
                        "rank": rank,
                        "code": code,
                        "drug": drug.drug,
                        "score": drug[rule],
                    }
                )
    return pd.DataFrame(picks)


def score(drugs, effects, kernels):
    data = effects.loc[drugs.index]
    y = data[NAMES].to_numpy()
    scores = drugs[
        [
            "number",
            "drug",
            "key",
            "tau_set",
            "known",
            "oral_match",
            "cluster",
            "tau_atp",
        ]
    ].copy()
    scores["direct"] = data.rescue
    scores["minimum"] = data.margin
    scores["p38"] = drugs.targets.str.split("|", regex=False).map(
        lambda x: int("MAPK14" in x)
    )
    fitted = []
    for method, k in kernels.items():
        estimate = smooth(k, y)
        scores[method] = (estimate - MINIMUM).min(axis=1)
        fitted.append(
            pd.DataFrame(estimate, index=drugs.index, columns=NAMES).assign(
                method=method
            )
        )
    scores[RULES] = scores[RULES].round(10)
    assert np.isfinite(scores[RULES]).all().all()
    return scores, pd.concat(fitted).reset_index()


def curves(plates, drugs):
    # Omit ambiguous technical labels and require exactly one of each per drug.
    valid = plates[plates.code.isin(drugs.index)]
    counts = valid.groupby(["code", "tech"]).size().unstack(fill_value=0)
    mask = counts.reindex(columns=[1, 2, 3], fill_value=0).eq(1).all(
        axis=1
    ) & counts.sum(axis=1).eq(3)
    common = drugs.loc[counts.index[mask]]
    kernels = similarity(common)
    for n in (1, 2, 3):
        for labels in combinations([1, 2, 3], n):
            measurements = outcome(plates[plates.tech.isin(labels)]).xs(1)
            ranking, _ = score(common, measurements, kernels)
            yield "-".join(map(str, labels)), ranking


def prepare(folder, write=False):
    collection = registry(folder)
    raw = wells(folder, [1], collection)
    paired, missing = plate_effects(raw)
    one = outcome(paired).xs(1)
    print(
        "repeat 1",
        len(raw),
        "wells with named compounds or controls,",
        len(missing),
        "unpaired",
    )
    data = collection.loc[
        collection.status.eq("ok") & collection.index.isin(one.index)
    ].copy()
    assert data.key.is_unique and data.index.is_monotonic_increasing
    kernels = similarity(data)
    data["cluster"] = connected_components(kernels["chem"] >= 0.60, directed=False)[1]
    data["tau_atp"] = tau(data)
    forecasts, features = score(data, one, kernels)
    first = shortlist(forecasts)
    verify(
        "registry.csv",
        collection.drop(
            columns=["smiles", "source_key", "pref_name", "phase"]
        ).reset_index(),
        write,
    )
    verify("first.csv", one.reset_index(), write)
    verify("forecasts.csv", forecasts.reset_index(), write)
    verify("picks.csv", first, write)
    verify("fitted.csv", features, write)
    digests = []
    for labels, tab in curves(paired, data):
        text = tab[RULES].to_csv(float_format="%.10f", lineterminator="\n")
        digests.append(
            {
                "technical_labels": labels,
                "n": len(tab),
                "ranking_sha256": hashlib.sha256(text.encode()).hexdigest(),
            }
        )
    verify("technical_subsets.csv", pd.DataFrame(digests), write)
    print({label: len(scope) for label, scope in subsets(forecasts).items()})
    print("BAY61", one.loc[POS, ["rescue", "margin"]].to_dict())
    return collection, paired, data, forecasts


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    _, _, _, scores = prepare(a.folder, a.write)
    for label in ["all", "oral"]:
        print(
            label,
            shortlist(scores)
            .query("panel==@label")
            .groupby("method")
            .drug.agg(list)
            .to_dict(),
        )
