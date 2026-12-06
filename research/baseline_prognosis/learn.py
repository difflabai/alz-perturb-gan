"""Fit or replay the ALZ model using only comparison-arm outcomes outside the test fold."""

import argparse
import sys

import pandas as pd

from trial import DESIGN, ROOT, participants, split

sys.path.insert(0, str(ROOT.parent / "participant_outcomes"))
import model

FEATURES = ["before", "covariate"]


def predict(data, fold, variant, seed, replay):
    train, test = split(data, fold)
    records = pd.concat([train, test.assign(after=float("nan"))], ignore_index=True)
    return model.run(
        records,
        fold,
        variant,
        seed,
        replay,
        features=FEATURES,
        outcome_fn=lambda frame: frame.after.to_numpy(dtype=float),
        study_root=ROOT,
        source_sha256=DESIGN["sha256"],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["fit", "replay"])
    parser.add_argument("fold", type=int, choices=[0, 1])
    parser.add_argument("variant", choices=["primary", "challenger"])
    parser.add_argument("seed", type=int, choices=[22, 251])
    args = parser.parse_args()
    predict(participants(), args.fold, args.variant, args.seed, args.mode == "replay")
