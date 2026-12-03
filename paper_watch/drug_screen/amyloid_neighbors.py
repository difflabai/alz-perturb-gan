"""Explain nonzero frozen votes and test sensitivity to loss of their strongest supporting hit."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs
from structures import FINGERPRINT

ROOT = Path(__file__).resolve().parent


def run(output):
    queue = pd.read_csv(ROOT / "amyloid_model/identity_checked_market.csv")
    panel = (
        pd.read_csv(ROOT / "amyloid_model/held_out.csv")
        .set_index("parent", verify_integrity=True)
        .sort_index()
    )
    retest = pd.read_csv(ROOT / "amyloid/parent_results.csv").set_index(
        "parent", verify_integrity=True
    )
    panel = panel.join(retest[["retest_status", "retest_ab42"]])
    fps = [FINGERPRINT.GetFingerprint(Chem.MolFromSmiles(s)) for s in panel.index]
    passed = panel.joint.to_numpy(dtype=bool)
    result = []
    for item in queue.itertuples(index=False):
        if item.predicted_joint == 0:
            continue
        fp = FINGERPRINT.GetFingerprint(Chem.MolFromSmiles(item.parent))
        similarity = np.asarray(DataStructs.BulkTanimotoSimilarity(fp, fps))
        order = np.argsort(-similarity, kind="stable")
        top = order[:5]
        influences = top[passed[top]]
        weights = similarity[top] / similarity[top].sum()
        if not np.isclose(
            item.predicted_joint, weights[passed[top]].sum(), rtol=1e-8, atol=1e-10
        ):
            raise ValueError(f"Could not reproduce neighbor vote for {item.ingredient}")
        strongest = influences[0]
        replacement = order[order != strongest][:5]
        threshold = similarity[top[-1]]
        above = similarity > threshold
        required_tied = 5 - int(above.sum())
        misses_at_cutoff = int((~passed & (similarity == threshold)).sum())
        guaranteed = bool(passed[above].any() or required_tied > misses_at_cutoff)
        for ix in influences:
            anchor = panel.iloc[ix]
            result.append(
                {
                    "rank": item.reviewed_rank,
                    "ingredient": item.ingredient,
                    "vote": item.predicted_joint,
                    "supporting_assay_drug": anchor.assay_names,
                    "supporting_parent": panel.index[ix],
                    "similarity_to_support": similarity[ix],
                    "support_ab42": anchor.ab42,
                    "support_survival": anchor.survival,
                    "support_retest_status": anchor.retest_status,
                    "support_retest_ab42": anchor.retest_ab42,
                    "support_for_all_fifth_place_tie_choices": guaranteed,
                    "replacement_positive_drugs": " | ".join(
                        panel.iloc[replacement[passed[replacement]]].assay_names
                    ),
                    "replacement_retest_status": " | ".join(
                        panel.iloc[replacement[passed[replacement]]].retest_status
                    ),
                    "support_after_omitting_top_positive_neighbor": bool(
                        passed[replacement].any()
                    ),
                }
            )
    pd.DataFrame(result).to_csv(output, index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, default=ROOT / "amyloid/model_supported.csv"
    )
    run(parser.parse_args().output)
