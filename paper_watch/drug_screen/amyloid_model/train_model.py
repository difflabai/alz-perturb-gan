"""Fit and audit structure-only Kondo rankings under the frozen molecular-family split."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import rdkit
import scipy
import sklearn
from rdkit import Chem, DataStructs
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.metrics import average_precision_score

HERE = Path(__file__).resolve().parent
DRUG_SCREEN = HERE.parent
sys.path.insert(0, str(DRUG_SCREEN))
from market_screen import describe_marketed, novelty_group, structure_keys
from structures import FINGERPRINT, parent_structure, structure_groups
from train import group_bootstrap, neighbors, random_tail, select_by_fold

HEADS = ["joint", "amyloid_only", "ab42", "ratio", "survival"]
MODELS = ["ridge", "neighbor"]
ENDPOINTS = ["ab42", "ratio", "survival"]
PROTOCOL_HASH = "8ff129c70e1c05e7eca58c2c0171ba94d65d496e7741ffc12e399e85ae8b12ac"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def panel_from(primary, identities):
    primary = pd.read_csv(primary)
    identities = pd.read_csv(identities, keep_default_na=False)
    drugs = primary.loc[~primary.vehicle].copy()
    lookup = identities.set_index("name", verify_integrity=True)
    # Missing snapshots mean the resolver hasn't finished, not a failed individual match.
    missing = set(drugs.screen_name) - set(lookup.index)
    if missing:
        raise ValueError(f"Identity snapshot lacks {len(missing)} assayed names")
    mapped = {}
    for name in drugs.screen_name.unique():
        row = lookup.loc[name]
        mapped[name] = (
            parent_structure(row.smiles) if row.n_compounds == 1 and row.smiles else ""
        )
    drugs["parent"] = drugs.screen_name.map(mapped)
    has_identity = drugs.parent != ""
    complete = np.isfinite(drugs[ENDPOINTS]).all(axis=1)
    covered = drugs[has_identity & complete]
    grouped = covered.groupby("parent", sort=True)
    panel = grouped.agg(
        assay_names=("screen_name", lambda s: " | ".join(sorted(set(s)))),
        n_source_rows=("source_row", "size"),
        ab42=("ab42", "max"),
        ratio=("ratio", "max"),
        survival=("survival", "min"),
    ).reset_index()
    panel["amyloid_only"] = (panel.ab42 <= 0.80) & (panel.ratio <= 1.00)
    panel["joint"] = panel.amyloid_only & (panel.survival >= 0.90)
    controls = primary.loc[primary.vehicle]
    coverage = {
        "vehicle_control_summary": {
            "row_labels": sorted(set(controls.screen_name)),
            "below_count_floor": int((controls.survival < 0.90).sum()),
            "median_relative_count": float(controls.survival.median())
            if len(controls)
            else None,
            "min_relative_count": float(controls.survival.min())
            if len(controls)
            else None,
            "max_relative_count": float(controls.survival.max())
            if len(controls)
            else None,
            "joint_hits": int(
                (
                    (controls.ab42 <= 0.80)
                    & (controls.ratio <= 1.00)
                    & (controls.survival >= 0.90)
                ).sum()
            ),
        },
        "total_rows": len(primary),
        "vehicle_rows": int(primary.vehicle.sum()),
        "pharmaceutical_rows": len(drugs),
        "unmapped_rows": int((~has_identity).sum()),
        "unmapped_unique_names": int(drugs.loc[~has_identity, "screen_name"].nunique()),
        "mapped_incomplete_rows": int((has_identity & ~complete).sum()),
        "included_source_rows": len(covered),
        "included_parents": len(panel),
    }
    return (
        panel,
        coverage,
        set(drugs.loc[has_identity, "parent"]),
        set(drugs.screen_name),
    )


def fit_predict(model, train_x, train_y, test_x, similarities):
    if model == "neighbor":
        return neighbors(similarities, train_y)
    return (
        Ridge(alpha=10.0, fit_intercept=True, solver="cholesky")
        .fit(train_x, train_y)
        .predict(test_x)
    )


def assess(panel, folds, groups, model, expectation):
    hit = panel.joint.to_numpy()
    amyloid = panel.amyloid_only.to_numpy()
    unsafe = panel.survival.to_numpy() < 0.90
    results = {}
    for label, actual in [("joint", hit), ("amyloid_only", amyloid)]:
        scores = panel[f"{model}_{label}"].to_numpy()
        selected = select_by_fold(scores, folds)
        panel[f"{model}_{label}_selected"] = selected
        true_hits = selected & hit
        results[label] = {
            "picks": int(selected.sum()),
            "joint_hits": int(true_hits.sum()),
            "amyloid_only_hits": int((selected & amyloid).sum()),
            "survival_failures": int((selected & unsafe).sum()),
            "amyloid_hits_failing_survival": int((selected & amyloid & unsafe).sum()),
            "fold_joint_hits": np.bincount(folds[true_hits], minlength=5).tolist(),
            "distinct_hit_families": int(np.unique(groups[true_hits]).size),
            "random_tail_for_joint_hits": random_tail(folds, hit, true_hits.sum()),
            "joint_precision_cluster_interval": group_bootstrap(
                groups, folds, hit, selected
            ),
            "average_precision_joint": float(average_precision_score(hit, scores)),
            "average_precision_own_endpoint": float(
                average_precision_score(actual, scores)
            ),
        }
    joint, masked = results["joint"], results["amyloid_only"]
    results["continuous_spearman"] = {
        col: float(spearmanr(panel[col], panel[f"{model}_{col}"]).statistic)
        for col in ENDPOINTS
    }
    results["advance_checks"] = {
        "at_least_five_hits": joint["joint_hits"] >= 5,
        "at_least_three_hit_families": joint["distinct_hit_families"] >= 3,
        "at_least_three_hit_folds": sum(n > 0 for n in joint["fold_joint_hits"]) >= 3,
        "double_random_expected_hits": joint["joint_hits"] >= 2 * expectation,
        "stratified_tail_at_most_0.025": joint["random_tail_for_joint_hits"] <= 0.025,
        "at_least_as_many_hits_as_survival_blind": joint["joint_hits"]
        >= masked["joint_hits"],
        "more_hits_or_fewer_survival_failures": joint["joint_hits"]
        > masked["joint_hits"]
        or joint["survival_failures"] < masked["survival_failures"],
    }
    return results


def eligible_market(model, panel, x, y, screen_parents, screen_names, out):
    snapshot = DRUG_SCREEN / "market/ingredients.csv"
    ingredients = pd.read_csv(snapshot, keep_default_na=False)
    market, _ = describe_marketed(ingredients)
    candidates = sorted(
        parent
        for parent, aliases in market.items()
        if parent not in screen_parents
        and not {n.upper().strip() for n in aliases} & screen_names
    )
    tau_parents = set(
        pd.read_csv(
            DRUG_SCREEN / "results/held_out_predictions.csv", usecols=["parent"]
        ).parent
    )
    training_mols = [Chem.MolFromSmiles(p) for p in panel.parent]
    known = [
        set(column) for column in zip(*(structure_keys(mol) for mol in training_mols))
    ]
    fps = [FINGERPRINT.GetFingerprint(mol) for mol in training_mols]
    mols = [Chem.MolFromSmiles(p) for p in candidates]
    test_x = np.array(
        [FINGERPRINT.GetFingerprintAsNumPy(m) for m in mols], dtype=np.float64
    )
    sim = np.array(
        [
            DataStructs.BulkTanimotoSimilarity(FINGERPRINT.GetFingerprint(m), fps)
            for m in mols
        ]
    )
    pred = fit_predict(model, x, y, test_x, sim)
    table = pd.DataFrame(pred, columns=[f"predicted_{s}" for s in HEADS])
    nearest_five = np.argsort(-sim, axis=1, kind="stable")[:, :5]
    table["joint_hits_among_five_neighbors"] = (
        y[nearest_five, 0].sum(axis=1).astype(int)
    )
    table["predicted_means_meet_all_cutoffs"] = (
        (table.predicted_ab42 <= 0.80)
        & (table.predicted_ratio <= 1.0)
        & (table.predicted_survival >= 0.90)
    )
    nearest = sim.argmax(axis=1)
    table["max_similarity"] = sim[np.arange(len(mols)), nearest]
    table["nearest_assay_parent"] = panel.parent.to_numpy()[nearest]
    keys = [structure_keys(mol) for mol in mols]
    table["shared_assay_connectivity"] = [
        k[0] in known[0] or bool(k[1] and k[1] in known[1]) for k in keys
    ]
    table["shared_assay_scaffold"] = [bool(k[2] and k[2] in known[2]) for k in keys]
    table["assay_similarity_at_least_065"] = table.max_similarity >= 0.65
    table["assay_relationship"] = [
        novelty_group(False, key, known, maximum).replace("training", "assay")
        for key, maximum in zip(keys, table.max_similarity)
    ]
    table["in_tau_training"] = [p in tau_parents for p in candidates]
    table["ingredient"] = [" | ".join(sorted(market[p])) for p in candidates]
    table["parent"] = candidates
    table = table.sort_values(["predicted_joint", "parent"], ascending=[False, True])
    table.insert(0, "rank", np.arange(1, len(table) + 1))
    table.to_csv(out / "marketed_predictions.csv", index=False, float_format="%.17g")
    return {
        "eligible": len(table),
        "nonzero_neighbor_joint_votes": int(
            (table.joint_hits_among_five_neighbors > 0).sum()
        ),
        "all_predicted_means_pass": int(table.predicted_means_meet_all_cutoffs.sum()),
        "top_ten_predicted_means_pass": int(
            table.predicted_means_meet_all_cutoffs.iloc[:10].sum()
        ),
        "top_ten": table.ingredient.iloc[:10].tolist(),
        "market_snapshot_sha256": digest(snapshot),
    }


def run(input_dir, out):
    if digest(HERE / "PROTOCOL.md") != PROTOCOL_HASH:
        raise ValueError("Expected the frozen amyloid-model protocol")
    out.mkdir(exist_ok=True, parents=True)
    source, identities = input_dir / "primary.csv", input_dir / "identities.csv"
    panel, coverage, screen_parents, screen_names = panel_from(source, identities)
    x, similarity, groups, folds = structure_groups(panel.parent.tolist())
    x = x.astype(np.float64)
    y = panel[HEADS].to_numpy(dtype=np.float64)
    panel["family"] = groups
    panel["fold"] = folds
    cross = folds[:, None] != folds
    if (
        similarity[cross].max() >= 0.65
        or panel.groupby("family").fold.nunique().max() != 1
    ):
        raise ValueError("Chemical-family split violation")
    for model in MODELS:
        predictions = np.empty_like(y)
        for f in range(5):
            test = folds == f
            if test.sum() < 10:
                raise ValueError("Not enough held-out parents for fixed shortlist")
            predictions[test] = fit_predict(
                model, x[~test], y[~test], x[test], similarity[np.ix_(test, ~test)]
            )
        for j, name in enumerate(HEADS):
            panel[f"{model}_{name}"] = predictions[:, j]
    expected = float(sum(10 * panel.loc[folds == f, "joint"].mean() for f in range(5)))
    results = {
        "protocol_sha256": PROTOCOL_HASH,
        "primary_sha256": digest(source),
        "identities_sha256": digest(identities),
        "coverage": coverage,
        "fold_sizes": np.bincount(folds).tolist(),
        "family_count": int(np.unique(groups).size),
        "largest_family": int(np.bincount(groups).max()),
        "max_cross_fold_similarity": float(similarity[cross].max()),
        "joint_hits": int(panel.joint.sum()),
        "amyloid_only_hits": int(panel.amyloid_only.sum()),
        "amyloid_hits_failing_survival": int((panel.amyloid_only & ~panel.joint).sum()),
        "expected_joint_hits_per_fifty": expected,
        "assay_survival_failures": int((panel.survival < 0.90).sum()),
        "versions": {
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scipy": scipy.__version__,
            "scikit-learn": sklearn.__version__,
            "rdkit": rdkit.__version__,
        },
    }
    passing = []
    for model in MODELS:
        results[model] = assess(panel, folds, groups, model, expected)
        if all(results[model]["advance_checks"].values()):
            passing.append(model)
    chosen = max(
        passing,
        key=lambda m: (results[m]["joint"]["joint_hits"], m == "neighbor"),
        default=None,
    )
    results["chosen"] = chosen
    if chosen is not None:
        results["market"] = eligible_market(
            chosen, panel, x, y, screen_parents, screen_names, out
        )
    elif (out / "marketed_predictions.csv").exists():
        raise ValueError("Use a clean output directory for a stopped run")
    panel.to_csv(out / "held_out.csv", index=False, float_format="%.17g")
    (out / "results.json").write_text(
        json.dumps(results, indent=2, allow_nan=False) + "\n"
    )
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=DRUG_SCREEN / "amyloid")
    parser.add_argument("--output", type=Path, default=HERE)
    args = parser.parse_args()
    print(json.dumps(run(args.inputs, args.output), indent=2, allow_nan=False))
