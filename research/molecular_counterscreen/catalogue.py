"""The original one-donor neuronal screen and identity-reviewed prospective list."""

import numpy as np
import pandas as pd

STUDY = "alz"


def catalogue(repo):
    root = repo / "paper_watch/drug_screen/amyloid_model"
    assay = pd.read_csv(root / "held_out.csv").rename(
        columns={"assay_names": "name", "parent": "smiles"}
    )
    assay["group"] = "neuronal assay"
    assay["target"] = np.log2(assay.survival.where(assay.survival > 0))
    market = (
        pd.read_csv(root / "identity_checked_market.csv")
        .query("retained")
        .rename(
            columns={"ingredient": "name", "parent": "smiles", "reviewed_rank": "rank"}
        )
    )
    market["group"] = "reviewed market"
    return pd.concat(
        [
            assay[
                [
                    "name",
                    "smiles",
                    "group",
                    "family",
                    "fold",
                    "target",
                    "joint",
                    "amyloid_only",
                    "neighbor_survival",
                ]
            ],
            market[
                ["name", "smiles", "rank", "group", "joint_hits_among_five_neighbors"]
            ],
        ],
        ignore_index=True,
    )
