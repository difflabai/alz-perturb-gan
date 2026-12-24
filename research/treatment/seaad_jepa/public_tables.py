"""Select aggregate columns from private scoring outputs. Does not push to Git."""

from __future__ import annotations

import argparse
import csv
import json
from math import isfinite
from pathlib import Path

import verify

SCORES = "profile_rmse mc_adjusted_rmse log_rmse spread_rmse zero_mae subtype_tv energy"
GENES = (
    "clec5a_training clec5a_held clec5a_mean high_not_ad_rmse "
    "top100_pair_agreement top100_held_agreement top100_train_agreement positive seeds"
)
# Stage errors are published only at the study level, after averaging fits.
# Never export a per-seed or per-fold row for a single held-out stage.
TABLES = {
    "scored": {
        "results": f"study arm step donors {SCORES} not_ad low intermediate high {GENES} contrast_seed_rms",
        "folds": f"fold arm step {SCORES} {GENES} contrast_seed_mse",
        "seeds": f"fold arm step seed {SCORES} clec5a clec5a_within",
        "training": (
            "fold arm seed release device steps seconds peak_mib grad_g grad_theta "
            "encoder_sha256 initial_g initial_prior initial_d checkpoint_sha256"
        ),
        "comparisons": "study reference gain_pct worst_stage_ratio people_improved donors lo hi",
    },
    "diagnostics": {
        "masking": (
            "fold arm seed donors same_cell other_cell gap closer effective_rank min_variance "
            "max_variance whitening_max_abs_error seconds checkpoint_sha256 masked_mse prediction_distance"
        ),
        "classifier": (
            "fold cells donors accuracy mean_donor_accuracy macro_recall mean_donor_tv "
            "recall_Micro-PVM_1 recall_Micro-PVM_2 recall_Micro-PVM_2_1-SEAAD "
            "recall_Micro-PVM_2_3-SEAAD recall_Micro-PVM_3-SEAAD recall_Micro-PVM_4-SEAAD"
        ),
    },
    "stages": {
        "components": (
            "arm profile_rmse within_mse centroid_mse stage_mse observed_stage_rms model_stage_rms "
            "stage_cosine own_centroid_rmse gain_using_stage_pct permutations_as_good"
        ),
        "shrinkage": "fold weight profile_rmse",
    },
    "external": {
        "transfer": "arm seed genes spearman sign_agreement_top100",
        "detection": (
            "study arm seed delta_log delta_detection frequency intensity unassigned "
            + " ".join(
                f"{k}_{v}"
                for k in verify.STAGES
                for v in ("detection", "mean_log", "if_positive")
            )
            + " held_detection_mae held_log_mae"
        ),
    },
}
TEXT = {
    "study": {"original", "cv"},
    "fold": {"original", "cv", "0", "1", "2"},
    "arm": {
        "jepa",
        "recon",
        "raw",
        "pca",
        "archived",
        "observed",
        "pooled",
        "shrinkage",
        "held",
    },
    "reference": {"recon", "raw", "pca", "archived", "observed", "pooled"},
    "release": {"0.9.7", "0.20.0"},
    "device": {"cpu", "cuda:0", "cuda:1"},
    "seed": {"mean", "0", "1", "2", "3", "4"},
}
HASHES = {
    "encoder_sha256",
    "initial_g",
    "initial_prior",
    "initial_d",
    "checkpoint_sha256",
}


def valid(key, value):
    if not isinstance(value, str):
        return False
    if value == "":
        return True
    if key in TEXT:
        return value in TEXT[key]
    if key in HASHES:
        return len(value) == 64 and not set(value) - set("0123456789abcdef")
    try:
        return isfinite(float(value))
    except ValueError:
        return False


def project(rows, spec):
    keys = spec.split()
    verify.require(
        rows and len(set(keys)) == len(keys) and set(keys) <= set(rows[0]),
        "Bad column specification",
    )
    out = []
    for row in rows:
        verify.require(
            all(valid(k, row[k]) for k in keys),
            "Unexpected type or label in public fields",
        )
        out.append({k: row[k] for k in keys})
    return out


def collect(work, out):
    verify.require(
        not out.exists() or not any(out.iterdir()), "Write to a new staging folder"
    )
    data = {}
    for subdir, family in TABLES.items():
        for name, columns in family.items():
            data[name] = project(verify.read(work / subdir, name), columns)
    decision = verify.report(work / "scored", "decision")
    perm = verify.report(work / "stages", "permutation")
    fields = [
        "donors",
        "seed",
        "draws",
        "measured_rmse",
        "pooled_rmse",
        "gain_pct",
        "permuted_lo",
        "permuted_median",
        "permuted_hi",
        "at_least_as_good",
        "tail_fraction_plus_one",
    ]
    verify.require(
        set(perm) == set(fields) and all(isfinite(x) for x in perm.values()),
        "Permutation schema",
    )
    out.mkdir(mode=0o700, exist_ok=True, parents=True)
    for k, rows in data.items():
        with (out / (k + ".csv")).open("w", newline="") as stream:
            writer = csv.DictWriter(
                stream, fieldnames=rows[0].keys(), lineterminator="\n"
            )
            writer.writeheader()
            writer.writerows(rows)
    for k, q in (("decision", decision), ("permutation", perm)):
        (out / (k + ".json")).write_text(
            json.dumps(q, indent=2, allow_nan=False) + "\n"
        )
    verify.benchmark(out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    collect(a.work, a.out)
