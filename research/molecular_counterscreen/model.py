"""Train or replay the ALZ Unified v17 joint proxy and abundance model."""

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location(
    "functional_forecast", ROOT.parent / "functional_transfer/forecast.py"
)
joint = importlib.util.module_from_spec(spec)
spec.loader.exec_module(joint)


def datasets():
    train = pd.read_csv(ROOT / "development.csv")
    test = pd.read_csv(ROOT / "reserved_inputs.csv")
    for frame in (train, test):
        if not frame.point.is_unique:
            raise ValueError("duplicate standardized chemical parent")
    if set(train.point) & set(test.point) or train.compound.nunique() != 1:
        raise ValueError("expected a pooled fit on separate chemical parents")
    return train, test


def freeze():
    train, out = datasets()
    x = train.proxy.to_numpy()
    y = train.target.to_numpy()
    q = out.proxy.to_numpy()
    z = (x - x.mean()) / x.std()
    slope = z @ (y - y.mean()) / (z @ z + 1)
    out["direct"] = q
    out["median"] = np.median(y)
    out["ridge"] = y.mean() + slope * (q - x.mean()) / x.std()
    out["local_median"] = [
        np.median(y[np.argsort(abs(x - value), kind="stable")[:15]]) for value in q
    ]
    for variant in joint.FORMULATION["variants"]:
        draws = []
        for seed in joint.FORMULATION["seeds"]:
            joint.fit(variant, seed, True, study_dir=ROOT)
            receipt = json.loads((ROOT / "fits" / f"{variant}-{seed}.json").read_text())
            draws.append(out.point.map(receipt["predictions"]))
        out[variant] = np.mean(draws, axis=0)
    out.to_csv(ROOT / "forecasts.csv", index=False, float_format="%.12g")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["fit", "freeze"])
    parser.add_argument("variant", nargs="?", choices=joint.FORMULATION["variants"])
    parser.add_argument("seed", nargs="?", type=int, choices=joint.FORMULATION["seeds"])
    args = parser.parse_args()
    if args.action == "freeze":
        freeze()
    elif args.variant is not None and args.seed is not None:
        datasets()
        joint.fit(args.variant, args.seed, False, study_dir=ROOT)
    else:
        parser.error("fit requires a variant and seed")
