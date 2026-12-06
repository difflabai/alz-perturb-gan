"""Calibrate a single event cutoff on source trials and score frozen risks."""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parent
TIMING = ROOT.parent / "treatment_timing"
sys.path.insert(0, str(TIMING))
from forecast import design, risk_over_time


def rows(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def write(name, records):
    with (ROOT / name).open("w") as stream:
        output = csv.DictWriter(stream, fieldnames=records[0], lineterminator="\n")
        output.writeheader()
        output.writerows(records)


def analyze_draws(draws, prevalence):
    """Calibrate tied scores exactly, and scan all attainable common cutoffs."""
    active, control = draws
    if active.shape != control.shape or not (0 <= prevalence <= 1):
        raise ValueError("Invalid arm draws or pooled prevalence")
    combined = np.concatenate(draws)
    desired = prevalence * len(combined)
    ordered = np.sort(combined)[::-1]
    cutoff = ordered[max(0, int(np.ceil(desired)) - 1)]
    fraction = (desired - np.sum(combined > cutoff)) / np.sum(combined == cutoff)
    if not 0 <= fraction <= 1:
        raise ValueError("Invalid cutoff tie weight")
    weights = (draws > cutoff) + fraction * (draws == cutoff)
    levels = np.unique(combined)
    # F_active(t) - F_control(t) equals the control-minus-active event risk for a strict cutoff.
    differences = (
        np.searchsorted(np.sort(active), levels, side="right")
        - np.searchsorted(np.sort(control), levels, side="right")
    ) / len(active)
    risks = {
        "zero": (draws > 0).mean(axis=1),
        "bounded": np.clip((draws + 1) / 2, 0, 1).mean(axis=1),
        "calibrated": weights.mean(axis=1),
    }
    if not np.isclose(risks["calibrated"].mean(), prevalence, atol=1e-12, rtol=0):
        raise ValueError("Source calibration failed")
    # Shared draw index and a shared tie-breaking uniform define one hypothetical pairing.
    changes = weights[1] - weights[0]
    return risks, dict(
        cutoff=float(cutoff),
        tie_weight=float(fraction),
        min_control_minus_active=float(differences.min()),
        max_control_minus_active=float(differences.max()),
        shared_noise_prevented=float(np.maximum(changes, 0).mean()),
        shared_noise_caused=float(np.maximum(-changes, 0).mean()),
    )


def freeze():
    from train import FORMULATION
    from model import run

    spec, arms, counts = design()
    empirical = np.array([k / n for k, n in (counts[a] for a in arms)])
    rates = {
        "empirical": empirical,
        "carry_forward": empirical,
        "pooled": np.repeat(
            sum(k for k, n in counts.values()) / sum(n for k, n in counts.values()), 2
        ),
    }
    details = []
    for variant in FORMULATION["variants"]:
        snapshots = []
        for seed in FORMULATION["seeds"]:
            run(
                variant,
                seed,
                True,
                source=TIMING / "source.csv",
                folder=TIMING / "fits",
                observe_replay_draws=lambda arms: snapshots.append(
                    np.stack(
                        [np.asarray(a, dtype=np.float64).reshape(-1) for a in arms]
                    )
                ),
            )
        if any(x.shape != (2, 4096) for x in snapshots):
            raise ValueError("Unexpected draw shape")
        readouts, diagnostics = analyze_draws(
            np.concatenate(snapshots, axis=1), empirical.mean()
        )
        for method, risks in readouts.items():
            rates[f"{variant}_{method}"] = risks
        details.append(
            dict(
                variant=variant,
                source_contrast=empirical[1] - empirical[0],
                **diagnostics,
            )
        )
    write("cutoffs.csv", details)
    write(
        "source_risks.csv",
        [
            dict(method=k, arm=a, risk=p)
            for k, ps in rates.items()
            for a, p in zip(arms, ps, strict=True)
        ],
    )
    frozen = []
    for setting in spec["evaluations"]:
        same = setting["cohort"] == "same_cohort"
        ratio = setting["duration"] / spec["source_duration"] - int(same)
        for method, ps in rates.items():
            for i, arm in enumerate(arms):
                if method == "carry_forward":
                    prob = 0.0 if same else ps[i]
                else:
                    prob = risk_over_time(ps[i], ratio)
                baseline = empirical[i] if same else 0.0
                frozen.append(
                    dict(
                        setting=setting["setting"],
                        method=method,
                        arm=arm,
                        interval_risk=prob,
                        cumulative_risk=baseline + (1 - baseline) * prob,
                    )
                )
    write("forecasts.csv", frozen)


def evaluate():
    sys.path.insert(0, str(ROOT.parent / "arm_transport"))
    from score import brier, paired_bounds

    spec, arms, _ = design()
    frozen = rows(ROOT / "forecasts.csv")
    scores, paired = [], []
    for outcome in rows(TIMING / "effects.csv"):
        key = outcome["setting"]
        pairs = [
            (int(outcome[f"{a}_interval_events"]), int(outcome[f"{a}_interval_n"]))
            for a in ("active", "control")
        ]
        fractions = [k / n for k, n in pairs]
        limits = [
            binomtest(k, n).proportion_ci(0.975, method="exact") for k, n in pairs
        ]
        forecasts = {}
        for r in frozen:
            if r["setting"] == key:
                forecasts.setdefault(r["method"], {})[r["arm"]] = float(
                    r["interval_risk"]
                )
        predictions = {m: [values[a] for a in arms] for m, values in forecasts.items()}
        primary = predictions["primary_calibrated"]
        for method, ps in predictions.items():
            loss = brier(ps, fractions)
            scores.append(dict(setting=key, method=method, mean_brier=loss))
            if method != "primary_calibrated":
                lower, upper = paired_bounds(primary, ps, limits)
                paired.append(
                    dict(
                        setting=key,
                        reference=method,
                        difference=brier(primary, fractions) - loss,
                        lower95=lower,
                        upper95=upper,
                    )
                )
    key = next(s["setting"] for s in spec["evaluations"] if s["role"] == "primary")
    references = {"primary_zero", "empirical", "carry_forward"}
    passed = {
        r["reference"]: bool(r["upper95"] < 0)
        for r in paired
        if r["setting"] == key and r["reference"] in references
    }
    if set(passed) != references:
        raise ValueError("Incomplete primary evaluation")
    write("scores.csv", scores)
    write("paired.csv", paired)
    (ROOT / "decision.json").write_text(
        json.dumps(
            dict(setting=key, passes_against=passed, advantage=all(passed.values())),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "score"))
    if parser.parse_args().stage == "freeze":
        freeze()
    else:
        evaluate()
