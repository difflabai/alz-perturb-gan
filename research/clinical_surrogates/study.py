"""Forecast a placebo- or comparator-adjusted clinical effect from its biomarker."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "functional_transfer"))
from forecast import FORMULATION, fit

ALZ_SHA = "d05242cc708831f50e7d6fca2f3166ab557727e630f03ba25b063b502716a12a"


def prepare():
    source = pd.read_csv(ROOT / "source.csv")
    if source.study.duplicated().any():
        raise ValueError("Only one comparison per source study is permitted")
    train = source.assign(
        proxy=-source.suvr_active_minus_control, target=-source.cdr_active_minus_control
    )[["study", "compound", "proxy", "target"]]
    if not np.isfinite(train[["proxy", "target"]]).all().all():
        raise ValueError("Nonfinite source contrast")
    train.to_csv(ROOT / "development.csv", index=False)
    return train


def baselines(train, queries):
    """Fit classical regressions with equal total weight for each drug."""
    x, y = train.proxy.to_numpy(), train.target.to_numpy()
    w = (1 / train.groupby("compound").compound.transform("size")).to_numpy()
    mean = np.average(x, weights=w)
    scale = np.sqrt(np.average((x - mean) ** 2, weights=w))
    z = (x - mean) / scale
    center = np.average(y, weights=w)
    ridge = (w * z * (y - center)).sum() / (1 + (w * z * z).sum())
    queries = np.asarray(queries)
    return pd.DataFrame(
        {
            "zero": np.zeros(len(queries)),
            "median": np.full(
                len(queries), train.groupby("compound").target.median().median()
            ),
            "anchored": queries * ((w * x * y).sum() / (w * x * x).sum()),
            "ridge": center + ridge * (queries - mean) / scale,
            "nearest": [
                np.average(
                    y[np.isclose(abs(x - q), min(abs(x - q)))],
                    weights=w[np.isclose(abs(x - q), min(abs(x - q)))],
                )
                for q in queries
            ],
        }
    )


def freeze(train):
    folds = []
    for drug, held in train.groupby("compound"):
        out = baselines(train[train.compound != drug], held.proxy)
        out.insert(0, "observed", held.target.to_numpy())
        out.insert(0, "study", held.study.to_numpy())
        out.insert(0, "compound", drug)
        folds.append(out)
    pd.concat(folds).to_csv(
        ROOT / "source_validation.csv", index=False, float_format="%.12g"
    )
    inputs = pd.read_csv(ROOT / "reserved_inputs.csv")
    predictions = baselines(train, inputs.proxy)
    for key in FORMULATION["variants"]:
        received = []
        for seed in FORMULATION["seeds"]:
            fit(key, seed, True, study_dir=ROOT)
            receipt = json.loads((ROOT / "fits" / f"{key}-{seed}.json").read_text())
            if receipt["updates"] != FORMULATION["updates"] or set(
                receipt["predictions"]
            ) != set(inputs.point):
                raise ValueError("Incomplete forecast receipt")
            received.append(inputs.point.map(receipt["predictions"]).to_numpy())
        predictions[key] = np.mean(received, axis=0)
    out = pd.concat([inputs, predictions], axis=1)
    out["outside_source_range"] = ~inputs.proxy.between(
        train.proxy.min(), train.proxy.max()
    )
    out.to_csv(ROOT / "frozen.csv", index=False, float_format="%.12g")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "fit", "freeze"])
    parser.add_argument("variant", nargs="?", choices=FORMULATION["variants"])
    parser.add_argument("seed", nargs="?", type=int, choices=FORMULATION["seeds"])
    args = parser.parse_args()
    if (
        hashlib.sha256(
            (ROOT.parent / "patient_outcomes/formulation.json").read_bytes()
        ).hexdigest()
        != ALZ_SHA
    ):
        raise ValueError("Expected the ALZ unified_v17 formulation")
    if args.action == "fit":
        if args.variant is None or args.seed is None:
            parser.error("fit requires a variant and seed")
        fit(args.variant, args.seed, False, study_dir=ROOT)
    else:
        train = prepare()
        if args.action == "freeze":
            freeze(train)


if __name__ == "__main__":
    main()
