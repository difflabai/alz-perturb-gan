"""Fit or replay the shared Alzheimer’s model using only the two development diseases."""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm, t

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "patient_outcomes"))
from fit import FORMULATION, run


def development():
    data = pd.read_csv(ROOT / "development.csv")
    expected = (data.comparison_benefit - data.index_benefit) / np.hypot(
        data.index_se, data.comparison_se
    )
    if (
        len(data) != 8
        or data.study.nunique() != 8
        or data.disease.value_counts().tolist() != [4, 4]
        or set(data.condition) != {"discrepancy"}
        or not np.allclose(expected, data.effect, rtol=1e-12, atol=1e-12)
    ):
        raise ValueError("Invalid development pairs")
    return data.effect.to_numpy()


def freeze(values):
    q = (np.arange(1000) + 0.5) / 1000
    result = pd.DataFrame(
        {
            "quantile": q,
            "unchanged": norm.ppf(q),
            "empirical": np.quantile(values, q, method="inverted_cdf"),
            "predictive_t": t.ppf(
                q,
                len(values) - 1,
                loc=values.mean(),
                scale=values.std(ddof=1) * np.sqrt(1 + 1 / len(values)),
            ),
        }
    )
    for variant in FORMULATION["variants"]:
        samples = []
        for seed in FORMULATION["seeds"]:
            run(
                variant,
                seed,
                True,
                ROOT,
                observe_replay_draws=lambda draws: samples.append(draws["discrepancy"]),
            )
        pooled = np.concatenate(samples)
        if len(pooled) != 1024 or not np.isfinite(pooled).all():
            raise ValueError("Incomplete generated draws")
        result[variant] = np.quantile(pooled, q, method="inverted_cdf")
    result.to_csv(ROOT / "distributions.csv", index=False, float_format="%.16g")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    fitting = commands.add_parser("fit")
    fitting.add_argument("variant", choices=FORMULATION["variants"])
    fitting.add_argument("seed", type=int, choices=FORMULATION["seeds"])
    commands.add_parser("freeze")
    args = parser.parse_args()
    values = development()
    if args.action == "fit":
        run(args.variant, args.seed, False, ROOT)
    else:
        freeze(values)
