"""Learn comparator-arm change from the source study and replay baseline-specific forecasts."""

import argparse
import hashlib

import numpy as np
import pandas as pd
from scipy.stats import t

from source import ROOT, pairs
import model


def source_pairs():
    df = pairs().dropna().sort_values("key").reset_index(drop=True)
    if df.key.duplicated().any() or df.before.nunique() < 2:
        raise ValueError("Expected distinct participants and variable baseline scores")
    return df.assign(change=df.after - df.before)


def predictions(data, variant, seed, replay):
    baseline = np.sort(data.before.unique())
    query = pd.DataFrame({"before": baseline, "fold": 1})
    records = pd.concat([data.assign(fold=0), query], ignore_index=True)
    fingerprint = hashlib.sha256(
        data.to_csv(index=False, float_format="%.17g").encode()
    ).hexdigest()
    return model.run(
        records,
        1,
        variant,
        seed,
        replay,
        features=["before"],
        outcome_fn=lambda d: d.change.to_numpy(dtype=float),
        study_root=ROOT,
        source_sha256=fingerprint,
    )


def curves(data):
    frame = pd.DataFrame({"baseline": np.sort(data.before.unique())})
    x, xt = model.standardize(
        data[["before"]].to_numpy(), frame[["baseline"]].to_numpy()
    )
    y = data.change.to_numpy()
    frame["no_change"] = 0.0
    frame["source_mean"] = y.mean()
    frame["empirical_kernel"] = model.smooth(x, y, xt)
    slope, intercept = np.polyfit(data.before, y, 1)
    frame["linear"] = slope * frame.baseline + intercept
    for variant in ("primary", "challenger"):
        frame[variant] = np.mean(
            [predictions(data, variant, seed, True) for seed in (22, 251)], axis=0
        )
    return frame


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="mode", required=True)
    fit = commands.add_parser("fit")
    fit.add_argument("variant", choices=["primary", "challenger"])
    fit.add_argument("seed", choices=[22, 251], type=int)
    commands.add_parser("replay")
    args = parser.parse_args()
    if args.mode == "fit":
        predictions(source_pairs(), args.variant, args.seed, False)
    else:
        data = source_pairs()
        change = data.change
        margin = t.ppf(0.975, len(data) - 1) * change.sem()
        pd.DataFrame(
            [
                dict(
                    paired_controls=len(data),
                    mean_baseline=data.before.mean(),
                    mean_change=change.mean(),
                    change_sd=change.std(),
                    mean_change_t_low95=change.mean() - margin,
                    mean_change_t_high95=change.mean() + margin,
                )
            ]
        ).to_csv(ROOT / "source_summary.csv", index=False, float_format="%.9f")
        curves(data).to_csv(ROOT / "curves.csv", index=False, float_format="%.10f")
