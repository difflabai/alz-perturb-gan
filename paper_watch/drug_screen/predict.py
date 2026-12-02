"""Score a SMILES using an all-data research checkpoint. Scores are assay margins in Z units."""

import argparse
from pathlib import Path

import numpy as np
import torch
from rdkit import Chem

from structures import FINGERPRINT, parent_structure
from train import HEADS, SEEDS, margin, network


def predict(checkpoint, smiles):
    parents = [parent_structure(s) for s in smiles]
    if not all(parents):
        raise ValueError("Supply one organic parent per SMILES")
    features = torch.from_numpy(
        np.stack(
            [
                FINGERPRINT.GetFingerprintAsNumPy(Chem.MolFromSmiles(parent))
                for parent in parents
            ]
        ).astype(np.float32)
    )
    result = []
    with np.load(checkpoint, allow_pickle=False) as saved, torch.no_grad():
        for seed in SEEDS:
            model = network()
            model.load_state_dict(
                {k: torch.from_numpy(saved[f"{seed}/{k}"]) for k in model.state_dict()}
            )
            model.eval()
            result.append(model(features).numpy() * saved["scale"] + saved["center"])
    return np.mean(result, axis=0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("smiles", nargs="+")
    args = parser.parse_args()
    predictions = predict(args.checkpoint, args.smiles)
    print("\t".join(["smiles", *HEADS, "joint_margin"]))
    for s, row, score in zip(args.smiles, predictions, margin(predictions)):
        print("\t".join([s, *(f"{v:.5f}" for v in row), f"{score:.5f}"]))
