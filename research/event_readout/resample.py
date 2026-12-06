"""Apply the frozen source cutoff to independent numerical draws from the same fitted models."""

import sys
import numpy as np

from readout import ROOT, TIMING, design, rows, write

sys.path.insert(0, str(ROOT.parent / "subgroup_transfer"))
from model import FORMULATION, forecast, run


def main():
    _, arms, counts = design()
    observed = np.array([counts[a][0] / counts[a][1] for a in arms])
    primary = {
        (r["method"], r["arm"]): float(r["risk"])
        for r in rows(ROOT / "source_risks.csv")
    }
    results = []
    for row in rows(ROOT / "cutoffs.csv"):
        variant = row["variant"]
        cutoff, tie = float(row["cutoff"]), float(row["tie_weight"])
        source = [primary[variant + "_calibrated", a] for a in arms]
        best_error = max(abs(observed - source))
        seeded = []
        for seed in FORMULATION["seeds"]:
            batches = []

            def check(model):
                def record(values):
                    draws = np.stack([np.asarray(v).reshape(-1) for v in values])
                    batches.append(
                        ((draws > cutoff) + tie * (draws == cutoff)).mean(axis=1)
                    )

                for batch in range(1, 9):
                    forecast(
                        model, len(arms), seed + 10000 * batch, observe_draws=record
                    )

            run(
                variant,
                seed,
                True,
                source=TIMING / "source.csv",
                folder=TIMING / "fits",
                on_replay=check,
            )
            seeded.append(batches)
        for batch, (a, c) in enumerate(np.mean(seeded, axis=0), 1):
            results.append(
                dict(
                    variant=variant,
                    batch=batch,
                    active=a,
                    control=c,
                    control_minus_active=c - a,
                    original_minimax_error=best_error,
                )
            )
    write("resamples.csv", results)


if __name__ == "__main__":
    main()
