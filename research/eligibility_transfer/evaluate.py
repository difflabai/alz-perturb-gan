"""Score source risk ratios at the observed external control risk."""

import argparse
import csv
import hashlib
import io
import json
from math import hypot, sqrt
from pathlib import Path
from statistics import NormalDist

ROOT = Path(__file__).resolve().parent


def read_trial(path):
    with path.open() as stream:
        control, intervention = csv.DictReader(stream)
    if (control["arm"], intervention["arm"]) != ("control", "intervention"):
        raise ValueError(f"Unexpected arm order in {path.name}")
    if control["trial"] != intervention["trial"]:
        raise ValueError(f"Different trials in {path.name}")
    margins = [
        (int(r["events"]), int(r["participants"])) for r in (control, intervention)
    ]
    if any(n <= 0 or not 0 <= e <= n for e, n in margins):
        raise ValueError(f"Invalid event margins in {path.name}")
    return margins


def wilson(events, n):
    z = NormalDist().inv_cdf(0.975)
    p = events / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return center - half, center + half


def observed_difference(control, intervention):
    c, a = (events / n for events, n in (control, intervention))
    cl, ch = wilson(*control)
    al, ah = wilson(*intervention)
    diff = a - c
    return diff, diff - hypot(a - al, ch - c), diff + hypot(ah - a, c - cl)


def model_ratio(setting):
    digest = hashlib.sha256((ROOT / "source.csv").read_bytes()).hexdigest()
    pooled_control = pooled_intervention = 0
    for seed in (22, 251):
        record = json.loads((ROOT / f"{setting}-{seed}.json").read_text())
        if (record["source_sha256"], record["seed"], record["setting"]) != (
            digest,
            seed,
            setting,
        ):
            raise ValueError("Model record mismatches source, seed or setting")
        if record["draws_per_arm"] != 4096 or not all(
            0 <= record[key] <= 4096 for key in ("control_hits", "intervention_hits")
        ):
            raise ValueError("Invalid binary draw counts")
        pooled_control += record["control_hits"]
        pooled_intervention += record["intervention_hits"]
    return (pooled_intervention + 0.5) / (pooled_control + 0.5)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    source_control, source_active = read_trial(ROOT / "source.csv")
    control, active = read_trial(ROOT / "external.csv")
    source_ratio = (source_active[0] / source_active[1]) / (
        source_control[0] / source_control[1]
    )
    target_control = control[0] / control[1]
    target_active = active[0] / active[1]
    ratios = {
        "ALZ primary": model_ratio("primary"),
        "ALZ challenger": model_ratio("challenger"),
        "No effect": 1.0,
        "Source counts": source_ratio,
        "Half log ratio": sqrt(source_ratio),
    }
    buf = io.StringIO(newline="")
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(
        [
            "method",
            "risk_ratio",
            "predicted_per_1000",
            "observed_per_1000",
            "absolute_error_per_1000",
        ]
    )
    for method, ratio in ratios.items():
        predicted = min(target_control * ratio, 1)
        values = [
            ratio,
            1000 * predicted,
            1000 * target_active,
            1000 * abs(predicted - target_active),
        ]
        writer.writerow([method, *(f"{v:.6f}" for v in values)])
    path = ROOT / "scores.csv"
    if args.write:
        path.write_text(buf.getvalue())
    elif path.read_text() != buf.getvalue():
        raise ValueError("External scores differ from saved scores")
    diff, lo, hi = observed_difference(control, active)
    print(
        f"Intervention minus control per 1,000: {1000 * diff:.2f} (95% interval {1000 * lo:.2f}, {1000 * hi:.2f})"
    )


if __name__ == "__main__":
    main()
