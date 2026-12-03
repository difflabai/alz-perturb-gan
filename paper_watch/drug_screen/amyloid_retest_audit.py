"""Audit second-exposure coverage of each frozen 50-pick list without refitting."""

import argparse
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent


def run(output):
    held = pd.read_csv(ROOT / "amyloid_model/held_out.csv").set_index(
        "parent", verify_integrity=True
    )
    measured = pd.read_csv(ROOT / "amyloid/parent_results.csv").set_index(
        "parent", verify_integrity=True
    )
    both = held.join(
        measured[["primary_pass", "retest_status", "retest_ab42", "retest_ratio"]],
        how="left",
        validate="one_to_one",
    )
    if both.primary_pass.isna().any() or not both.primary_pass.eq(both.joint).all():
        raise ValueError(
            "Original and modeled assay labels do not agree on every parent"
        )
    counts = {}
    trace = []
    for method in (
        "neighbor_joint",
        "neighbor_amyloid_only",
        "ridge_joint",
        "ridge_amyloid_only",
    ):
        picks = both[both[method + "_selected"]]
        hits = picks[picks.joint]
        counts[method] = {
            "selected": len(picks),
            "any_selected_with_retest": int(picks.retest_status.ne("unmeasured").sum()),
            "primary_hits": len(hits),
            "primary_hit_retest_status": hits.retest_status.value_counts().to_dict(),
        }
        trace.append(
            hits[
                [
                    "assay_names",
                    "fold",
                    "ab42",
                    "survival",
                    "retest_status",
                    "retest_ab42",
                    "retest_ratio",
                ]
            ].assign(method=method)
        )
    pd.concat(trace).to_csv(output / "held_out_followup.csv")
    (output / "held_out_followup.json").write_text(json.dumps(counts, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "amyloid")
    run(parser.parse_args().output)
