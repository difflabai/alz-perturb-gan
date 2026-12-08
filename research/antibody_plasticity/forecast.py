"""Commit Br.4 forecasts using only the Br.1 development measurements."""

import argparse
import hashlib

import numpy as np
import pandas as pd
from source import HERE, table

STEPS = (750, 1500, 3000)


def distributions():
    path = HERE / "Br1_markers.csv"
    marks = pd.read_csv(path, dtype={"arm": str})
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    for (ab, arm), block in marks.groupby(["antibody", "arm"], sort=True):
        yield ab, arm, "empirical", "source", 0, block.fepsp.to_numpy()
        for method in ["primary", "challenger"]:
            both = {step: [] for step in STEPS}
            for seed in [22, 251]:
                with np.load(
                    HERE / "weights" / f"{ab}-{arm}-{method}-{seed}.npz"
                ) as fit:
                    assert (
                        str(fit["antibody"]) == ab
                        and str(fit["arm"]) == arm
                        and str(fit["input_sha256"]) == digest
                    )
                    for step in STEPS:
                        sample = (
                            fit[f"draws_{step}"].astype(float) * fit["sd"] + fit["mean"]
                        )
                        both[step].append(sample)
                        yield ab, arm, method, str(seed), step, sample
            for step, arr in both.items():
                yield ab, arm, method, "ensemble", step, np.concatenate(arr)


def contrasts(frame):
    rows = []
    for group, g in frame.groupby(["antibody", "method", "seed", "updates"]):
        values = g.set_index("arm")["mean"]
        if "3" not in values or "5" not in values:
            continue
        gap = values["vehicle"] - values["challenge"]
        low = (values["3"] - values["challenge"]) / gap
        high = (values["5"] - values["challenge"]) / gap
        rows.append(
            (
                *group,
                gap,
                low,
                high,
                high - low,
                bool(gap > 0 and low >= 0.5 and high - low < 0.15),
            )
        )
    return pd.DataFrame(
        rows,
        columns=[
            "antibody",
            "method",
            "seed",
            "updates",
            "control_gap",
            "restore_3",
            "restore_5",
            "added",
            "omit_5",
        ],
    )


def forecast(write):
    rows = []
    for ab, arm, method, seed, step, draws in distributions():
        rows.append(
            (
                ab,
                arm,
                method,
                seed,
                step,
                len(draws),
                draws.mean(),
                draws.std(ddof=0),
                *np.quantile(draws, [0.1, 0.5, 0.9]),
            )
        )
    for v in pd.read_csv(HERE / "Br1_bars.csv", dtype={"arm": str}).itertuples():
        rows.append(
            (
                v.antibody,
                v.arm,
                "drawn_bar",
                "source",
                0,
                0,
                v.bar,
                np.nan,
                np.nan,
                np.nan,
                np.nan,
            )
        )
    out = pd.DataFrame(
        rows,
        columns=[
            "antibody",
            "arm",
            "method",
            "seed",
            "updates",
            "n_values",
            "mean",
            "sd",
            "q10",
            "q50",
            "q90",
        ],
    )
    table(out, "forecasts.csv", write)
    table(contrasts(out), "dose_forecasts.csv", write)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true")
    forecast(p.parse_args().write)
