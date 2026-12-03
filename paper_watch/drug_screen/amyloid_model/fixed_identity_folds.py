"""Remove labeled heterogeneous products while retaining the original chemical-family folds."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
from corrected_identities import score_split
from train_model import DRUG_SCREEN, HERE, panel_from, structure_groups


def rerun(source, ids, original, removed):
    clean = source[~source.screen_name.isin(removed)]
    with TemporaryDirectory() as directory:
        path = Path(directory) / "primary.csv"
        clean.to_csv(path, index=False)
        panel, *_ = panel_from(path, ids)
    reference = original.loc[panel.parent]
    x, similarity, *_ = structure_groups(panel.parent.tolist())
    x = x.astype(float)
    groups = reference.family.to_numpy()
    folds = reference.fold.to_numpy()
    return score_split(panel, x, similarity, groups, folds)


def main():
    original = pd.read_csv(HERE / "held_out.csv").set_index(
        "parent", verify_integrity=True
    )
    source = pd.read_csv(DRUG_SCREEN / "amyloid/primary.csv")
    ids = DRUG_SCREEN / "amyloid/identities.csv"
    classes = pd.read_csv(HERE / "registry_nonchemicals.csv")
    removed = set(classes.loc[classes.panel == "assay", "name"])
    result = {
        k: rerun(source, ids, original, names)
        for k, names in [
            ("benzalkonium_only", {"BENZALKONIUM CHLORIDE"}),
            ("all_fda_exact_mixtures_and_polymers", removed),
        ]
    }
    (HERE / "fixed_identity_folds.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
