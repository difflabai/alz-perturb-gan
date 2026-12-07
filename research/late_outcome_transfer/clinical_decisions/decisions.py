"""Evaluate the frozen threshold scenarios against the archived group outcomes."""

import argparse
import hashlib
import json
from itertools import pairwise
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent
THRESHOLDS = (0, 0.01, 0.025, 0.05, 0.10)


def threshold_loss(benefit, predicted, threshold):
    if (predicted > threshold) == (benefit > threshold):
        return 0.0
    return abs(benefit - threshold)


def mean_threshold_loss(benefit, predicted):
    cap = THRESHOLDS[-1]
    # Utility is linear between the observed and predicted decision boundaries.
    edges = sorted(
        {0, cap, *(value for value in (benefit, predicted) if 0 < value < cap)}
    )
    integral = sum(
        (right - left) * threshold_loss(benefit, predicted, (left + right) / 2)
        for left, right in pairwise(edges)
    )
    return integral / cap


def evaluate():
    source = (ROOT.parent / "results.json").read_bytes()
    digest = hashlib.sha256(source).hexdigest()
    if digest not in (ROOT / "PROTOCOL.md").read_text():
        raise ValueError("Archived predictions differ from the protocol")
    archive = json.loads(source)
    arms = json.loads((ROOT.parent / "early.json").read_text())["arms"]
    rates = archive["late_rates"]
    reference = rates[arms[0][0]]
    observed = {arm: reference - rates[arm] for arm, *_ in arms[1:]}
    models = {}
    for name, forecast in archive["forecast"].items():
        if set(forecast) != set(observed):
            raise ValueError(f"Arm mismatch in {name}")
        estimates = {arm: reference - value for arm, value in forecast.items()}
        losses = [mean_threshold_loss(observed[a], estimates[a]) for a in observed]
        models[name] = {
            "forecast_absolute_benefit": estimates,
            "act_at_thresholds": {
                a: [b > t for t in THRESHOLDS] for a, b in estimates.items()
            },
            "mean_loss_per_1000": 1000 * mean(losses),
        }
    return {
        "source_sha256": digest,
        "absolute_risk_thresholds": THRESHOLDS,
        "observed_absolute_benefit": observed,
        "observed_act_at_thresholds": {
            a: [b > t for t in THRESHOLDS] for a, b in observed.items()
        },
        "forecasts": models,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--write", action="store_true", help="Refresh the archived decision table"
    )
    args = parser.parse_args()
    output = json.dumps(evaluate(), indent=2, allow_nan=False) + "\n"
    path = ROOT / "decisions.json"
    if args.write:
        path.write_text(output)
    elif path.read_text() != output:
        raise SystemExit("Decision table differs from its frozen inputs")
