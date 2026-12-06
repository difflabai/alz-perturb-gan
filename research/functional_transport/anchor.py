"""Test a change-score readout on identical empirical and generated pairs in both directions."""

import argparse
import math

import numpy as np
import pandas as pd
from forecast import DESIGN, priority
from score import status
from train import ROOT, data, model, predict


def support_row(reverse, population, values, target):
    low, high = np.quantile(values, [0.05, 0.95])
    return {
        "direction": "reverse" if reverse else "forward",
        "population": population,
        "q05": low,
        "median": np.median(values),
        "q95": high,
        "target_earlier_available": len(target),
        "target_inside_middle_90_percent": int(
            ((target >= low) & (target <= high)).sum()
        ),
    }


def forecasts(reverse, support=None):
    train, target, _ = data(reverse)
    x, y, q = [col.to_numpy() for col in (train.earlier, train.later, target.earlier)]
    z, zt = model.standardize(x[:, None], q[:, None])
    slope, intercept = np.polyfit(x, y, 1)
    raw = model.smooth(z, y, zt)
    # Reweight differences and add them to each person's measured starting value.
    estimates = {
        "source_kernel": raw,
        "source_kernel_anchored": q + model.smooth(z, y - x, zt),
        "linear": slope * q + intercept,
        "mean_change": q + (y - x).mean(),
        "carry_forward": q,
    }
    if support is not None:
        support.append(support_row(reverse, "observed_source", x, q))
    for variant in ("primary", "challenger"):
        generated_earlier = []
        direct, anchored = [], []
        for seed in (22, 251):
            stored = []
            values = predict(
                variant, seed, True, reverse=reverse, observe_draws=stored.append
            )
            if not np.array_equal(values.index.to_numpy(), target.key.to_numpy()):
                raise ValueError("Returned patient order differs")
            (samples,) = stored
            x_generated = samples[:, 0] * x.std() + x.mean()
            generated_earlier.append(x_generated)
            reconstructed = model.smooth(samples[:, :1], x_generated, zt)
            direct.append(values.to_numpy())
            anchored.append(q + values.to_numpy() - reconstructed)
        if support is not None:
            support.append(
                support_row(reverse, variant, np.concatenate(generated_earlier), q)
            )
        estimates[variant] = np.mean(direct, axis=0)
        estimates[variant + "_anchored"] = np.mean(anchored, axis=0)
    method_rows = []
    for method, estimate in estimates.items():
        method_rows.append(
            pd.DataFrame(
                {
                    "key": target.key,
                    "earlier": q,
                    "method": method,
                    "forecast": estimate,
                    "direction": "reverse" if reverse else "forward",
                }
            )
        )
    return pd.concat(method_rows, ignore_index=True)


def score():
    frozen = pd.read_csv(ROOT / "anchor_forecasts.csv")
    forward = pd.read_csv(ROOT / "target_outcomes.csv")
    reverse = pd.read_csv(ROOT / "development.csv")
    rows = []
    for (direction, method), group in frozen.groupby(["direction", "method"]):
        labels = (reverse if direction == "reverse" else forward)[["key", "later"]]
        d = group.merge(labels, on="key", validate="one_to_one").dropna()
        error = d.forecast - d.later
        risk = (
            d.forecast - DESIGN["threshold"]
            if DESIGN["rule"] == "above_level"
            else DESIGN["threshold"] - (d.forecast - d.earlier)
        )
        d["shortfall"] = status(d.earlier, d.later)
        ranked = d.set_index("key").loc[priority(d, risk)]
        slots = (len(d) + 1) // 2
        rows.append(
            {
                "direction": direction,
                "method": method,
                "paired": len(d),
                "mae": error.abs().mean(),
                "bias": error.mean(),
                "slots": slots,
                "known_found": int(ranked.shortfall.iloc[:slots].sum()),
                "known_total": int(ranked.shortfall.sum()),
            }
        )
    pd.DataFrame(rows).to_csv(
        ROOT / "anchor_scores.csv", index=False, float_format="%.9f"
    )
    inputs = pd.read_csv(ROOT / "target_inputs.csv")
    target = inputs.merge(forward, on="key", validate="one_to_one")
    target["shortfall"] = status(target.earlier, target.later)
    primary = pd.read_csv(ROOT / "forecasts.csv").merge(
        target, on="key", validate="many_to_one"
    )
    counts = []
    for method, g in primary.groupby("method"):
        ranked = g.sort_values("priority")
        total = int(ranked.shortfall.sum())
        for fraction in (0.8, 0.9, 1.0):
            needed = math.ceil(total * fraction)
            count = (
                int(
                    np.flatnonzero(
                        ranked.shortfall.fillna(False).to_numpy(dtype=bool).cumsum()
                        >= needed
                    )[0]
                    + 1
                )
                if needed
                else 0
            )
            counts.append(
                {
                    "method": method,
                    "fraction": fraction,
                    "known_shortfalls": total,
                    "needed": needed,
                    "assessments": count,
                    "unknown_included": int(ranked.shortfall.iloc[:count].isna().sum()),
                }
            )
    pd.DataFrame(counts).to_csv(ROOT / "workload.csv", index=False)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=["freeze", "score"])
    args = cli.parse_args()
    if args.mode == "freeze":
        support = []
        pd.concat([forecasts(False, support), forecasts(True, support)]).to_csv(
            ROOT / "anchor_forecasts.csv", index=False, float_format="%.10f"
        )
        pd.DataFrame(support).to_csv(
            ROOT / "support.csv", index=False, float_format="%.9f"
        )
    else:
        score()
