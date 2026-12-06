"""Train the two ALZ variants or reproduce all forecasts from saved weights."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "functional_transfer"))
from forecast import FORMULATION, fit


def freeze():
    train = pd.read_csv(ROOT / "development.csv")
    inputs = pd.read_csv(ROOT / "reserved_inputs.csv")
    x, y = train.proxy, train.target
    z = (x - x.mean()) / x.std(ddof=0)
    slope = np.dot(z, y - y.mean()) / (1 + np.dot(z, z))
    pred = pd.DataFrame(
        {
            "carry_control": inputs.proxy,
            "mean_log_ratio": inputs.proxy + (y - x).mean(),
            "median_active": np.median(y),
            "ridge": y.mean() + slope * (inputs.proxy - x.mean()) / x.std(ddof=0),
        }
    )
    for arm in FORMULATION["variants"]:
        estimates = []
        for seed in FORMULATION["seeds"]:
            fit(arm, seed, True, study_dir=ROOT)
            receipt = json.loads((ROOT / "fits" / f"{arm}-{seed}.json").read_text())
            mapped = inputs.point.map(receipt["predictions"])
            if mapped.isna().any():
                raise ValueError("incomplete seed predictions")
            estimates.append(mapped)
        pred[arm] = np.mean(estimates, axis=0)
    rates = np.exp(pred)
    rates.insert(0, "point", inputs.point)
    rates.to_csv(ROOT / "forecasts.csv", index=False, float_format="%.12g")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["fit", "freeze"])
    parser.add_argument("variant", nargs="?", choices=FORMULATION["variants"])
    parser.add_argument("seed", nargs="?", type=int, choices=FORMULATION["seeds"])
    args = parser.parse_args()
    if args.action == "fit":
        if args.variant is None or args.seed is None:
            parser.error("fit requires variant and seed")
        fit(args.variant, args.seed, False, study_dir=ROOT)
    else:
        freeze()
