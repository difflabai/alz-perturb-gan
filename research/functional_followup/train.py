"""Refit or replay functional changes from people outside the requested test fold."""

import argparse
import hashlib
import sys
import tempfile
from pathlib import Path

import pandas as pd
from cohort_input import cohort

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "patient_outcomes"))
from fit import FORMULATION, run


def participants():
    rows = cohort().copy()
    if rows.index.has_duplicates or rows.index.hasnans or rows.arm.isna().any():
        raise ValueError("Invalid participant ID or assignment")
    rows["key"] = [
        hashlib.sha256(f"functional-followup-v17/{i}".encode()).hexdigest()
        for i in rows.index
    ]
    rows = rows.sort_values("key").set_index("key")
    rows["fold"] = rows.groupby("arm").cumcount() % 3
    return rows


def split(data, fold):
    train = data.loc[data.fold != fold, ["arm", "current", "target", "final"]].dropna()
    query = data.loc[data.fold == fold, ["arm", "current", "target"]].dropna()
    if set(query.arm) - set(train.arm) or train.arm.value_counts().min() < 2:
        raise ValueError("Insufficient training participants for an arm")
    return train, query


def model_changes(train, fold, variant, seed, replay):
    with tempfile.TemporaryDirectory(prefix="functional-change-") as folder:
        dest = Path(folder)
        training = pd.DataFrame(
            dict(
                study=train.index,
                condition=train.arm.to_numpy(),
                effect=(train.final - train.current).to_numpy(),
            )
        )
        training.to_csv(dest / "development.csv", index=False)
        draws = {}
        run(
            variant,
            seed,
            replay,
            study_dir=dest,
            fit_directory=ROOT / "fits" / f"fold-{fold}",
            observe_replay_draws=draws.update,
        )
        return draws


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("fit", "replay"))
    parser.add_argument("fold", type=int, choices=range(3))
    parser.add_argument("variant", choices=FORMULATION["variants"])
    parser.add_argument("seed", type=int, choices=FORMULATION["seeds"])
    args = parser.parse_args()
    train, _ = split(participants(), args.fold)
    model_changes(train, args.fold, args.variant, args.seed, args.mode == "replay")
