"""Evaluate the saved structure model and load two brain RNA references."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
SCREEN = HERE.parents[1] / "paper_watch/drug_screen"
sys.path.insert(0, str(SCREEN))
from predict import predict
from structures import parent_structure
from train import HEADS, margin


def assay_scores():
    # The tau model has no dose input. Score each parent only once.
    drugs = pd.DataFrame(json.loads((HERE / "panel.json").read_text())).drop_duplicates(
        "smiles"
    )
    values = predict(SCREEN / "results/network.npz", drugs.smiles)
    scores = pd.DataFrame(values, columns=["replay_" + c for c in HEADS])
    scores["replay_margin"] = margin(values)
    scores["name"] = drugs.name.tolist()
    scores["parent"] = drugs.smiles.map(parent_structure).tolist()
    known = pd.read_csv(SCREEN / "results/held_out_predictions.csv")
    columns = [
        "parent",
        "fold",
        "network",
        "network_worst_tau",
        "network_worst_viability",
        "ridge",
        "worst_tau",
        "worst_viability",
        "hit",
    ]
    result = scores.merge(
        known[columns], on="parent", how="left", validate="one_to_one"
    )
    result.rename(
        columns={"network": "held_out_margin", "ridge": "held_out_ridge"}, inplace=True
    )
    return result.set_index("name")


def references():
    psych = pd.read_csv(HERE / "profiles.csv.gz", index_col="gene")["PsychAD"]
    with np.load(HERE.parents[1] / "cellgemma-alz/run/p2_seaad_signatures.npz") as f:
        sea = pd.Series(f["sig_seaad_Immune"], index=f["genes"]).groupby(level=0).mean()
    return {"PsychAD": psych, "SEAAD": sea}, {"tau.csv": assay_scores()}
