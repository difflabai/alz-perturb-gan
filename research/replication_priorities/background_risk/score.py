"""Score the saved forecasts and separate background error from treatment-effect error."""

import argparse
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "risk_readout"))
from calibrate import read, table

UNIT_SCALE = 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    data = read(HERE / "observed.csv")
    targets = {(r["drug"], r["trial"]): r for r in data}
    planned = {(r["drug"], r["trial"]) for r in read(HERE / "design.csv")}
    if set(targets) != planned or len(data) != len(planned):
        raise ValueError("Each planned trial needs one observation")
    trial_errors, all_errors = [], defaultdict(lambda: defaultdict(list))
    seen = set()
    for f in read(HERE / "forecasts.csv"):
        row_key = (f["drug"], f["trial"], f["background"], f["effect"], f["scale"])
        if row_key in seen:
            raise ValueError(f"Duplicate forecast: {row_key}")
        seen.add(row_key)
        drug, trial = f["drug"], f["trial"]
        r = targets[drug, trial]
        c = UNIT_SCALE * float(r["control_numerator"]) / float(r["control_denominator"])
        a = UNIT_SCALE * float(r["active_numerator"]) / float(r["active_denominator"])
        b = float(r["reported_benefit"])
        pc, pa, pb = (float(f[name]) for name in ("control", "active", "benefit"))
        diagnostic = (
            pb if not f["proportion_averted"] else c * float(f["proportion_averted"])
        )
        background_error, remaining_error = pb - diagnostic, diagnostic - b
        trial_errors.append(
            [
                drug,
                trial,
                f["background"],
                f["effect"],
                f["scale"],
                *[
                    f"{v:.8f}"
                    for v in (
                        c,
                        a,
                        b,
                        pc - c,
                        pa - a,
                        pb - b,
                        background_error,
                        remaining_error,
                    )
                ],
            ]
        )
        if f["background"] != "population sensitivity":
            all_errors[f["background"], f["effect"], f["scale"]][drug].append(
                (abs(pc - c), abs(pa - a), abs(pb - b), abs(diagnostic - b))
            )
    table(
        HERE / "trial_errors.csv",
        [
            "drug",
            "trial",
            "background",
            "effect",
            "scale",
            "observed_control",
            "observed_active",
            "observed_benefit",
            "control_error",
            "active_error",
            "benefit_error",
            "benefit_error_from_background",
            "benefit_error_with_observed_control",
        ],
        trial_errors,
        args.write,
    )
    scores = []
    drugs = sorted({drug for drug, _ in planned})
    decisions = {}
    for key, by_drug in all_errors.items():
        if set(by_drug) != set(drugs) or sum(map(len, by_drug.values())) != len(
            planned
        ):
            raise ValueError("Incomplete program coverage")
        # Each drug has equal weight even when it contributed several follow-up studies.
        for omitted in [None, *drugs]:
            kept = [d for d in drugs if d != omitted]
            metrics = [
                mean(mean(row[i] for row in by_drug[d]) for d in kept) for i in range(4)
            ]
            if key[0] == "same program" and key[2] == "additive":
                decisions[key[1], omitted or "none"] = (metrics[1], metrics[2])
            scores.append(
                [
                    *key,
                    omitted or "none",
                    len(kept),
                    sum(len(by_drug[d]) for d in kept),
                    *[f"{v:.8f}" for v in metrics],
                ]
            )
    table(
        HERE / "scores.csv",
        [
            "background",
            "effect",
            "scale",
            "omitted_drug",
            "programs",
            "trials",
            "control_mae",
            "active_mae",
            "benefit_mae",
            "benefit_mae_with_observed_control",
        ],
        scores,
        args.write,
    )

    checks = []
    for model in ("primary", "challenger"):
        for omitted in ["none", *drugs]:
            active, benefit = decisions[model, omitted]
            for reference in ("anchor", "empirical", "no_effect"):
                control_active, control_benefit = decisions[reference, omitted]
                checks.append(
                    [
                        model,
                        omitted,
                        reference,
                        f"{active - control_active:.8f}",
                        f"{benefit - control_benefit:.8f}",
                        active < control_active and benefit < control_benefit,
                    ]
                )
    table(
        HERE / "advancement.csv",
        [
            "model",
            "omitted_drug",
            "reference",
            "active_mae_difference",
            "benefit_mae_difference",
            "improved_both",
        ],
        checks,
        args.write,
    )


if __name__ == "__main__":
    main()
