"""Fit the source-trial transfer model or replay forecasts from frozen weights."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "functional_transfer"))
from forecast import FORMULATION, fit


def log_odds_ratio(a, na, b, nb):
    return np.log((a + 0.5) / (na - a + 0.5)) - np.log((b + 0.5) / (nb - b + 0.5))


def prepare():
    source = pd.read_csv(ROOT / "source.csv")
    spec = json.loads((ROOT / "design.json").read_text())
    x = source.loc[
        (source.ont_active + source.ont_control >= 5)
        & (source.tra_active + source.tra_control >= 5)
    ].copy()
    for prefix, column in [("ont", "proxy"), ("tra", "target")]:
        x[column] = log_odds_ratio(
            *(
                x[prefix + "_" + s]
                for s in ("active", "active_n", "control", "control_n")
            )
        )
    x["compound"] = x.system
    x["point"] = x.term
    held = x.system.isin(spec["excluded_systems"])
    train = x[~held & ~x.term.isin(spec["harm_terms"])].copy()
    test = x[held]
    if spec["term_filter"] == "fracture":
        test = test[test.term.str.contains("fracture", case=False, regex=False)]
    if spec["primary"] not in set(test.term) or set(test.system) & set(train.system):
        raise ValueError("source split failed")
    train[["compound", "point", "proxy", "target"]].to_csv(
        ROOT / "development.csv", index=False
    )
    test[["compound", "point", "proxy"]].to_csv(
        ROOT / "reserved_inputs.csv", index=False
    )
    return train, test.copy()


def freeze():
    train, test = prepare()
    w = 1 / train.groupby("system").term.transform("size").to_numpy()
    x = train.proxy.to_numpy()
    x0 = np.average(x, weights=w)
    sd = np.sqrt(np.average((x - x0) ** 2, weights=w))
    z = (x - x0) / sd
    y0 = np.average(train.target, weights=w)
    slope = np.sum(w * z * (train.target - y0)) / (1 + np.sum(w * z**2))
    var = (
        1 / (test.tra_active + 0.5)
        + 1 / (test.tra_control + 0.5)
        + 1 / (test.tra_active_n - test.tra_active + 0.5)
        + 1 / (test.tra_control_n - test.tra_control + 0.5)
    )
    preds = pd.DataFrame(
        {
            "term": test.term,
            "system": test.system,
            "no_difference": 0.0,
            "ontarget": test.proxy,
            "transcend": test.target,
            "shrunk_transcend": test.target * np.log(2) ** 2 / (np.log(2) ** 2 + var),
            "ridge": y0 + slope * (test.proxy - x0) / sd,
        }
    )
    for arm in FORMULATION["variants"]:
        draws = []
        for seed in FORMULATION["seeds"]:
            fit(arm, seed, True, study_dir=ROOT)
            metadata = json.loads((ROOT / "fits" / f"{arm}-{seed}.json").read_text())
            pred = test.term.map(metadata["predictions"])
            if pred.isna().any():
                raise ValueError("checkpoint lacks a frozen event term")
            draws.append(pred)
        preds[arm] = np.mean(draws, axis=0)
    preds.to_csv(ROOT / "forecasts.csv", index=False, float_format="%.12g")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "fit", "freeze"])
    parser.add_argument("variant", nargs="?", choices=FORMULATION["variants"])
    parser.add_argument("seed", nargs="?", type=int, choices=FORMULATION["seeds"])
    args = parser.parse_args()
    if args.action == "fit":
        if args.variant is None or args.seed is None:
            parser.error("fit requires a variant and seed; run prepare before fitting")
        fit(args.variant, args.seed, False, study_dir=ROOT)
    elif args.action == "freeze":
        freeze()
    else:
        prepare()
