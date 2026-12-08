"""Freeze class probabilities, including simple carry-forward and pooled methods."""

import argparse

import numpy as np
from source import CLASSES, ROOT, read, save


def forecasts():
    development = read("development.csv")
    frequencies = np.array([float(x["share_pct"]) / 100 for x in development])
    rates = np.array([int(x["month3"]) / 100 for x in development])
    predictions = {
        ("class_rate", 0, "na", 0, "na"): rates,
        ("pooled", 0, "na", 0, "na"): np.full(len(rates), rates @ frequencies),
        ("night14", 0, "na", 0, "na"): np.array(
            [int(x["night14"]) / 100 for x in development]
        ),
    }
    for variant in ("primary", "challenger"):
        for step in (750, 1500, 3000):
            for repeat in (0, 1):
                for readout in ("risk", "soft"):
                    estimates = []
                    for seed in (22, 251):
                        with np.load(ROOT / "weights" / f"{variant}-{seed}.npz") as w:
                            values = w[f"{readout}_{step}_{repeat}"]
                        estimates.append(values)
                        predictions[variant, step, str(seed), repeat, readout] = values
                    predictions[variant, step, "mean", repeat, readout] = np.mean(
                        estimates, axis=0
                    )
    rows = []
    for (method, step, seed, repeat, readout), values in predictions.items():
        for name, value in zip(CLASSES, values, strict=True):
            rows.append(
                {
                    "method": method,
                    "step": step,
                    "seed": seed,
                    "repeat": repeat,
                    "readout": readout,
                    "class": name,
                    "risk": value,
                    "flag": int(value >= 0.5),
                }
            )
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true")
    save("forecasts.csv", forecasts(), p.parse_args().write)
