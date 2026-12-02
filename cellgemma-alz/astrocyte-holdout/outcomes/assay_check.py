"""Check the four repeated target names and a lab exposure in source-data workbooks."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from measure import file_hash, read_strict_table

VALIDATION = "sourcedata_PhenoScreen_validation_heatmap.xlsx"
SETUP = "Sourcedata_PhenoScreen_assay_setup.xlsx"


def check(source, out):
    assert file_hash(source / VALIDATION, "md5") == "6f42cf24073daf530effd4bf65926072"
    assert file_hash(source / SETUP, "md5") == "fb26a9c0b1d231b95fafbf7b7754e454"
    earlier = json.loads((out / "summary.json").read_text())
    shared = sorted(
        set(earlier["SEA_shortlist"]["shared"])
        | set(earlier["cellrox"]["low10"]["shared"])
    )
    flow = read_strict_table(source / VALIDATION, 2).set_index("gene")
    imaging = read_strict_table(source / VALIDATION, 1).set_index("gene")
    both = sorted(set(shared).intersection(flow.index, imaging.index))
    arrayed = {
        k: {
            "cellrox_flow": float(flow.loc[k, "cellrox_iA"]),
            "cellrox_imaging": float(imaging.loc[k, "iA_mean_cellrox_per_nucl"]),
            "bip_flow": float(flow.loc[k, "bip_iA"]),
            "bip_imaging": float(imaging.loc[k, "iA_mean_bip_per_nucl"]),
        }
        for k in both
    }
    plate = read_strict_table(source / SETUP, 1)
    raw = plate.loc[
        plate.Celltype.eq("iA")
        & plate.marker.eq("CellROX")
        & plate.drug.str.fullmatch("Drug[0-5]"),
        ["drug", "bio_rep", "CellROX"],
    ].copy()
    raw["dose_index"] = raw.drug.str[-1].astype(int)
    raw["CellROX"] = raw.CellROX.astype(float)
    matrix = raw.pivot(index="bio_rep", columns="dose_index", values="CellROX")
    assert matrix.shape == (3, 6) and np.isfinite(matrix).all().all()
    rows = []
    screening_dose = []
    for rep in matrix.index:
        training = matrix.drop(index=rep)
        midpoint = float(training.loc[:, [0, 5]].mean(0).mean())
        screen_midpoint = float(training.loc[:, [0, 3]].mean(0).mean())
        screening_dose.append(
            {
                "rep": rep,
                "control": float(matrix.loc[rep, 0]),
                "screening_exposure": float(matrix.loc[rep, 3]),
                "screening_to_control_ratio": float(
                    matrix.loc[rep, 3] / matrix.loc[rep, 0]
                ),
                "threshold_from_other_reps": screen_midpoint,
                "classified_control_correctly": bool(
                    matrix.loc[rep, 0] <= screen_midpoint
                ),
                "classified_screening_exposure_correctly": bool(
                    matrix.loc[rep, 3] > screen_midpoint
                ),
            }
        )
        rows.append(
            {
                "rep": rep,
                "control": float(matrix.loc[rep, 0]),
                "challenge": float(matrix.loc[rep, 5]),
                "threshold_from_other_reps": midpoint,
                "classified_control_correctly": bool(matrix.loc[rep, 0] <= midpoint),
                "classified_challenge_correctly": bool(matrix.loc[rep, 5] > midpoint),
                "challenge_to_control_ratio": float(
                    matrix.loc[rep, 5] / matrix.loc[rep, 0]
                ),
                "six_level_rho": float(
                    spearmanr(matrix.columns, matrix.loc[rep]).statistic
                ),
            }
        )
    result = {
        "queried_genes": shared,
        "arrayed_log2_changes": arrayed,
        "no_arrayed_measurement": sorted(set(shared) - set(both)),
        "held_replicate_calls": rows,
        "exploratory_calibration_at_100_uM": screening_dose,
        # Descriptive follow-up: apply the same cross-validated thresholds to all
        # intermediate levels without fitting on them or choosing a new cutoff.
        "calls_by_dose": [
            {
                "dose_index": int(level),
                "called_exposed": sum(
                    int(matrix.loc[r["rep"], level] > r["threshold_from_other_reps"])
                    for r in rows
                ),
                "n": len(rows),
            }
            for level in matrix.columns
        ],
        "correct": sum(
            int(r["classified_control_correctly"])
            + int(r["classified_challenge_correctly"])
            for r in rows
        ),
        "total": len(rows) * 2,
    }
    (out / "assay_check.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    check(args.source, args.out)
