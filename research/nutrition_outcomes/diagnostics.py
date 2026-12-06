"""Compare matched generator draws when only the treatment arm changes."""

import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "subgroup_transfer"))
from model import FORMULATION, run


def main():
    rows = []
    for variant in FORMULATION["variants"]:
        for seed in FORMULATION["seeds"]:
            draws = []
            run(
                variant,
                seed,
                True,
                source=ROOT / "source.csv",
                folder=ROOT / "fits",
                observe_replay_draws=draws.extend,
            )
            active, control = draws
            if active.shape != control.shape or active.shape[1] != 1:
                raise ValueError("Expected paired draws of a single outcome")
            differences = np.abs(active - control)
            rows.append(
                {
                    "variant": variant,
                    "seed": seed,
                    "pairs": len(active),
                    "max_absolute_score_change": float(differences.max()),
                    "mean_absolute_score_change": float(differences.mean()),
                    "event_classification_changes": int(
                        np.count_nonzero((active > 0) != (control > 0))
                    ),
                }
            )
    with (ROOT / "arm_diagnostics.csv").open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
