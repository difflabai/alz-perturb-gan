"""Freeze ordinal category forecasts using only the first trial's outcomes."""

import numpy as np
import pandas as pd

from model import ARMS, FORMULATION, ROOT, observed_rows, run


def smoothed(counts):
    counts = np.asarray(counts) + 0.5
    return counts / counts.sum()


def matched(a, c):
    return {
        "better": float((a > c).mean()),
        "better_by_two": float((a >= c + 2).mean()),
        "worse": float((a < c).mean()),
        "same": float((a == c).mean()),
    }


def freeze():
    source = observed_rows(pd.read_csv(ROOT / "source.csv"))
    forecasts = []
    examples = []

    def record(arm, method, counts):
        forecasts.append(
            dict(
                arm=arm,
                method=method,
                **dict(zip(source.columns, smoothed(counts), strict=True)),
            )
        )

    for arm in ARMS:
        record(arm, "observed", source.loc[arm])
        record(arm, "pooled", source.sum())
    for setting in FORMULATION["variants"]:
        samples = {}
        for arm in ARMS:
            fits = [
                run(arm, setting, seed, replay=True) for seed in FORMULATION["seeds"]
            ]
            samples[arm] = np.concatenate([labels for _, labels in fits])
            for readout in ["soft", "hard"]:
                record(
                    arm,
                    setting + "_" + readout,
                    np.sum(
                        [4096 * np.array(stats[readout]) for stats, _ in fits], axis=0
                    ),
                )
        a, c = samples["active"], samples["control"]
        pairs = {
            "shared_draw_index": (a, c),
            "shuffled_control": (a, np.random.default_rng(1729).permutation(c)),
            "aligned_ranks": (np.sort(a), np.sort(c)),
            "reversed_ranks": (np.sort(a), np.sort(c)[::-1]),
        }
        for method, (active, control) in pairs.items():
            examples.append(
                dict(
                    variant=setting,
                    pairing=method,
                    draws=len(a),
                    **matched(active, control),
                )
            )
    pd.DataFrame(forecasts).to_csv(
        ROOT / "forecasts.csv", index=False, float_format="%.16g"
    )
    pd.DataFrame(examples).to_csv(
        ROOT / "couplings.csv", index=False, float_format="%.16g"
    )


if __name__ == "__main__":
    freeze()
