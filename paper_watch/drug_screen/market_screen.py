"""Replay the frozen inference-first oral-drug screen from the committed identity snapshot."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from predict import predict
from rdkit import Chem, DataStructs, rdBase
from rdkit.Chem import Descriptors
from rdkit.Chem.Scaffolds import MurckoScaffold
from structures import FINGERPRINT, parent_structure
from train import HEADS, MODELS, margin, neighbors

BASE = Path(__file__).resolve().parent
RESULTS = BASE / "results"
MARKET = BASE / "market"


def structure_keys(mol):
    key = Chem.MolToInchiKey(mol).split("-")[0]
    return (
        Chem.MolToSmiles(mol, isomericSmiles=False),
        key,
        MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False),
    )


def describe_marketed(ingredients):
    groups, audit = {}, []
    for row in ingredients.itertuples(index=False):
        status, parent = "included", ""
        if row.n_compounds != 1 or not row.smiles:
            status = "missing or ambiguous identity"
        else:
            parent = parent_structure(row.smiles)
            if not parent:
                status = "no single organic parent"
            else:
                mol = Chem.MolFromSmiles(parent)
                if any(a.GetAtomicNum() == 0 for a in mol.GetAtoms()):
                    status = "unspecified structure"
                elif Descriptors.MolWt(mol) > 900:
                    status = "parent above 900 Da"
                else:
                    groups.setdefault(parent, []).append(row.name)
        audit.append((row.name, status, parent))
    return groups, pd.DataFrame(audit, columns=["ingredient", "status", "parent"])


def novelty_group(exact, keys, known, similarity):
    if exact:
        return "training parent"
    connectivity, inchikey, scaffold = keys
    if connectivity in known[0] or (inchikey and inchikey in known[1]):
        return "training connectivity"
    if (scaffold and scaffold in known[2]) or similarity >= 0.65:
        return "unseen analog"
    return "unseen, no direct family link"


def retrospective(panel, names, confirmations):
    known = panel[panel.index.isin(names)].copy()
    known["ingredient"] = [names[p] for p in known.index]
    selected = []
    for fold, group in known.groupby("fold"):
        for method in MODELS:
            top = (
                group.sort_index()
                .sort_values(method, ascending=False, kind="stable")
                .iloc[0]
            )
            selected.append(
                {
                    "fold": int(fold),
                    "method": method,
                    "ingredient": top.ingredient,
                    "parent": top.name,
                    "hit": bool(top.hit),
                    "fold_hits": int(group.hit.sum()),
                    "fold_size": len(group),
                }
            )
    picks = pd.DataFrame(selected)
    hits = known[known.hit][["ingredient", "worst_tau", "worst_viability"]].join(
        confirmations[["confirmation_repeat_positive"]], how="left"
    )
    hits["original_margin"] = np.minimum(-2 - hits.worst_tau, hits.worst_viability + 1)
    hits = hits.sort_values("original_margin", ascending=False)
    summary = {
        "matched_parents": len(known),
        "original_hits": len(hits),
        "picks_per_model": int(picks.fold.nunique()),
        "successful_picks": {
            k: int(v) for k, v in picks.groupby("method").hit.sum().items()
        },
        "expected_random_hits": float(known.groupby("fold").hit.mean().sum()),
    }
    return picks, hits, summary


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(identities, output):
    output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    panel_file = RESULTS / "held_out_predictions.csv"
    confirmation_file = RESULTS / "confirmation_subset.csv"
    checkpoint = RESULTS / "network.npz"
    panel = pd.read_csv(panel_file).set_index("parent").sort_index()
    confirmations = pd.read_csv(confirmation_file).set_index("parent")
    training_mols = [Chem.MolFromSmiles(s) for s in panel.index]
    known = [
        set(column) for column in zip(*(structure_keys(mol) for mol in training_mols))
    ]
    fingerprints = [FINGERPRINT.GetFingerprint(mol) for mol in training_mols]
    ingredients = pd.read_csv(identities, keep_default_na=False)
    groups, audit = describe_marketed(ingredients)
    names = {p: " | ".join(sorted(n)) for p, n in groups.items()}
    records, unseen_sims = [], []
    for parent in sorted(names):
        mol = Chem.MolFromSmiles(parent)
        similarity = DataStructs.BulkTanimotoSimilarity(
            FINGERPRINT.GetFingerprint(mol), fingerprints
        )
        nearest = int(np.argmax(similarity))
        group = novelty_group(
            parent in panel.index, structure_keys(mol), known, similarity[nearest]
        )
        records.append(
            {
                "parent": parent,
                "ingredient": names[parent],
                "group": group,
                "max_similarity": similarity[nearest],
                "nearest_training_parent": panel.index[nearest],
            }
        )
        if group.startswith("unseen"):
            unseen_sims.append(similarity)
    market = pd.DataFrame(records).set_index("parent")
    unseen = market[market.group.str.startswith("unseen")].copy()
    predictions = predict(checkpoint, unseen.index)
    for head, column in zip(HEADS, predictions.T):
        unseen["network_" + head] = column
    unseen["network_margin"] = margin(predictions)
    unseen["predicted_pass"] = (predictions[:, 2] < -2) & (predictions[:, 3] >= -1)
    baseline = neighbors(np.asarray(unseen_sims), panel[list(HEADS)].to_numpy())
    unseen["neighbor_margin"] = margin(baseline)
    unseen = unseen.sort_values("network_margin", ascending=False, kind="stable")
    unseen["within_group_rank"] = unseen.groupby("group", sort=False).cumcount() + 1
    picks, hits, summary = retrospective(panel, names, confirmations)
    audit = audit.join(market.group.rename("model_relationship"), on="parent")
    audit.to_csv(output / "identity_audit.csv", index=False)
    unseen.to_csv(output / "predictions.csv", float_format="%.9g")
    picks.to_csv(output / "held_out_picks.csv", index=False)
    hits.to_csv(output / "measured_hits.csv", float_format="%.9g", na_rep="unmeasured")
    receipt = {
        "eligible_ingredients": len(ingredients),
        "ingredient_resolution": dict(Counter(audit.status)),
        "distinct_eligible_parents": len(market),
        "relationship": dict(Counter(market.group)),
        "predicted_passes": {
            k: int(v) for k, v in unseen.groupby("group").predicted_pass.sum().items()
        },
        "retrospective": summary,
        "rdkit_version": rdBase.rdkitVersion,
        "torch_version": str(torch.__version__),
        "input_sha256": {
            p.name: digest(p)
            for p in (checkpoint, panel_file, confirmation_file, identities)
        },
    }
    (output / "screen.json").write_text(json.dumps(receipt, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--identities", type=Path, default=MARKET / "ingredients.csv")
    parser.add_argument("--output", type=Path, default=MARKET)
    args = parser.parse_args()
    main(args.identities, args.output)
