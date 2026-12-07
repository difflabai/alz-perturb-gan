"""Transfer earlier treatment odds contrasts to the reported late comparator rate."""

import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent
SPEC_FILE = ROOT.parent / "replication_priorities/inputs/formulation.json"


def late_rates(followup):
    def probability(value):
        if followup["measure"] == "reported_percent":
            return value / 100
        if followup["measure"] == "events_over_people":
            events, total = value
            if not 0 <= events <= total:
                raise ValueError("Invalid late count")
            return events / total
        if followup["measure"] == "conditional_km_percent":
            early, late = value
            if not 0 <= early <= late < 100:
                raise ValueError("Invalid cumulative incidence")
            return (late - early) / (100 - early)
        raise ValueError("Unknown outcome definition")

    return {arm: probability(data) for arm, data in followup["arms"].items()}


def log_odds(prob):
    if not 0 < prob < 1:
        raise ValueError("An interior probability is required")
    return math.log(prob) - math.log1p(-prob)


def fit_contrasts(encoding, variant, seed, arms):
    path = ROOT / "fits" / f"{encoding}-{variant}-{seed}.json"
    fit = json.loads(path.read_text())
    if (
        (fit["encoding"], fit["variant"], fit["seed"]) != (encoding, variant, seed)
        or fit["source_sha256"]
        != hashlib.sha256((ROOT / "early.json").read_bytes()).hexdigest()
        or fit["formulation_sha256"]
        != hashlib.sha256(SPEC_FILE.read_bytes()).hexdigest()
    ):
        raise ValueError("Archived fit does not match its source and ALZ settings")
    if (
        set(fit["hits"]) != set(arms)
        or fit["draws"] != 4096
        or not all(0 <= h <= fit["draws"] for h in fit["hits"].values())
    ):
        raise ValueError("Archived readout differs from the registered arms")
    odds = {
        arm: log_odds((h + 0.5) / (fit["draws"] + 1)) for arm, h in fit["hits"].items()
    }
    return {arm: odds[arm] - odds[arms[0]] for arm in arms[1:]}


def evaluate():
    spec = json.loads(SPEC_FILE.read_text())
    source = json.loads((ROOT / "early.json").read_text())["arms"]
    observed = late_rates(json.loads((ROOT / "followup.json").read_text()))
    arms = [a for a, _, _ in source]
    if set(observed) != set(arms):
        raise ValueError("Late arm names differ from the early arms")
    early_odds = {a: log_odds(e / n) for a, e, n in source}
    reference = arms[0]
    direct = {a: early_odds[a] - early_odds[reference] for a in arms[1:]}
    contrasts = {
        "direct": direct,
        "half": {a: v / 2 for a, v in direct.items()},
        "no_contrast": dict.fromkeys(direct, 0.0),
    }
    source_fidelity = {}
    for encoding in ("binary", "spread"):
        for variant in ("primary", "challenger"):
            name = f"{encoding}_{variant}"
            fits = [
                fit_contrasts(encoding, variant, seed, arms) for seed in spec["seeds"]
            ]
            contrasts[name] = {a: mean(f[a] for f in fits) for a in direct}
            source_fidelity[name] = {
                a: [f[a] / direct[a] for f in fits] for a in direct
            }
    anchor = log_odds(observed[reference])
    predictions = {
        name: {a: 1 / (1 + math.exp(-anchor - effect)) for a, effect in by_arm.items()}
        for name, by_arm in contrasts.items()
    }
    errors = {
        name: mean(abs(p - observed[a]) for a, p in by_arm.items())
        for name, by_arm in predictions.items()
    }
    source_pass = all(
        0.5 <= ratio <= 1.5
        for values in source_fidelity["spread_primary"].values()
        for ratio in values
    )
    baseline_pass = all(
        errors["spread_primary"] < errors[m] - 1e-12
        for m in ("direct", "half", "no_contrast")
    )
    return {
        "early_log_odds_differences": direct,
        "late_rates": observed,
        "source_ratios_by_seed": source_fidelity,
        "forecast": predictions,
        "mean_absolute_error": errors,
        "passes_source": source_pass,
        "beats_baselines": baseline_pass,
        "prioritize_replication": source_pass and baseline_pass,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    content = json.dumps(evaluate(), indent=2) + "\n"
    path = ROOT / "results.json"
    if args.write:
        path.write_text(content)
    elif path.read_text() != content:
        raise ValueError("Late scores differ from the archive")
