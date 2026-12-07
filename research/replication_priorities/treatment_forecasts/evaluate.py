"""Learn treatment-effect multipliers on other diseases and score held-out trials."""

import argparse
import math
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from clinical_events.evaluate import effect, read, rendered, table

RAW = "trial frequencies"
GAN = "primary positive"
LEARNED_RAW = "learned trial multiplier"
LEARNED_GAN = "learned ParticleGAN multiplier"
METHODS = (
    "zero",
    RAW,
    "half trial difference",
    GAN,
    "primary continuous",
    "challenger positive",
    LEARNED_RAW,
    LEARNED_GAN,
)
PROCESS_OUTCOME = "Case management and treatment starts"


def counts(row, phase):
    return tuple(
        int(row[f"{phase}_{arm}_{stat}"])
        for arm in ("active", "control")
        for stat in ("events", "n")
    )


def observations():
    studies = []
    for row in read(HERE / "panel.csv"):
        source_events, source_n, control_events, control_n = counts(row, "source")
        active, active_n, control, comparison_n = counts(row, "target")
        source_diff = source_events / source_n - control_events / control_n
        study = dict(row)
        study["observed"] = active / active_n - control / comparison_n
        study["interval"] = effect(active, active_n, control, comparison_n)
        study[RAW], study["half trial difference"], study["zero"] = (
            source_diff,
            source_diff / 2,
            0.0,
        )
        for name in (GAN, "primary continuous", "challenger positive"):
            prefix = name.replace(" ", "_")
            study[name] = float(row[prefix + "_active"]) - float(
                row[prefix + "_control"]
            )
        studies.append(study)
    if len({s["comparison"] for s in studies}) != len(studies):
        raise ValueError("Panel contains a repeated comparison")
    return studies


def weights(studies):
    family_sizes = Counter((s["disease"], s["development_family"]) for s in studies)
    families_per_disease = Counter(disease for disease, _ in family_sizes)
    if not family_sizes:
        raise ValueError("Empty panel")
    return [
        1
        / (
            len(families_per_disease)
            * families_per_disease[s["disease"]]
            * family_sizes[s["disease"], s["development_family"]]
        )
        for s in studies
    ]


def multiplier(train, method):
    w = weights(train)
    denominator = sum(v * s[method] ** 2 for s, v in zip(train, w, strict=True))
    if denominator == 0:
        return 0.0
    numerator = sum(
        v * s[method] * s["observed"] for s, v in zip(train, w, strict=True)
    )
    return min(1.0, max(0.0, numerator / denominator))


def closer_over_interval(candidate, reference, interval):
    if math.isclose(candidate, reference, abs_tol=1e-12, rel_tol=0):
        return "identical forecasts"
    # Squared-distance difference is linear in the unknown trial contrast.
    differences = [(candidate - y) ** 2 - (reference - y) ** 2 for y in interval]
    if max(differences) < 0:
        return "learned ParticleGAN"
    if min(differences) > 0:
        return "trial frequencies"
    return "unresolved"


def metrics(selected, method):
    w = weights(selected)
    errors = [100 * (s[method] - s["observed"]) for s in selected]
    mae = sum(v * abs(e) for v, e in zip(w, errors, strict=True))
    rmse = math.sqrt(sum(v * e * e for v, e in zip(w, errors, strict=True)))
    return [mae, rmse]


def analyze(studies, name):
    primary = [s for s in studies if s["role"] == "primary"]
    diseases = sorted({s["disease"] for s in primary})
    fits, forecasts, stability, summary = [], [], [], []
    for held in diseases:
        train = [s for s in primary if s["disease"] != held]
        target = [s for s in studies if s["disease"] == held]
        source_families = sorted(
            {(s["disease"], s["development_family"]) for s in train}
        )
        for method, calibrated in ((RAW, LEARNED_RAW), (GAN, LEARNED_GAN)):
            factor = multiplier(train, method)
            for s in target:
                s[calibrated] = factor * s[method]
            fits.append(
                [
                    name,
                    held,
                    method,
                    len(train),
                    len(source_families),
                    *rendered([factor]),
                ]
            )
            for dropped in source_families:
                keep = [
                    s
                    for s in train
                    if (s["disease"], s["development_family"]) != dropped
                ]
                stability.append(
                    [
                        name,
                        held,
                        method,
                        *dropped,
                        *rendered([multiplier(keep, method)]),
                    ]
                )
        for s in target:
            lower, upper = s["interval"]
            observed = s["observed"]
            resolution = closer_over_interval(s[LEARNED_GAN], s[RAW], s["interval"])
            for method in METHODS:
                estimate = s[method]
                error = estimate - observed
                forecasts.append(
                    [
                        name,
                        held,
                        s["comparison"],
                        s["role"],
                        method,
                        *rendered(
                            100 * x
                            for x in (
                                estimate,
                                observed,
                                lower,
                                upper,
                                error,
                                abs(error),
                            )
                        ),
                        resolution if method == LEARNED_GAN else "",
                    ]
                )
    for disease in [*diseases, "all"]:
        selected = [s for s in primary if disease == "all" or s["disease"] == disease]
        for method in METHODS:
            summary.append(
                [
                    name,
                    disease,
                    method,
                    len(selected),
                    len({(s["disease"], s["development_family"]) for s in selected}),
                    *rendered(metrics(selected, method)),
                ]
            )
    return fits, forecasts, stability, summary


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--write", action="store_true")
    args = cli.parse_args()
    all_studies = observations()
    outputs = [[], [], [], []]
    for name, cohort in (
        ("full panel", all_studies),
        (
            "without treatment starts",
            [s for s in all_studies if s["comparison"] != PROCESS_OUTCOME],
        ),
    ):
        results = analyze([dict(s) for s in cohort], name)
        for dest, rows in zip(outputs, results, strict=True):
            dest.extend(rows)
    specs = [
        (
            "multipliers.csv",
            [
                "analysis",
                "held_out",
                "source_forecast",
                "training_comparisons",
                "training_families",
                "multiplier",
            ],
        ),
        (
            "predictions.csv",
            [
                "analysis",
                "held_out",
                "comparison",
                "role",
                "method",
                "predicted_pp",
                "observed_pp",
                "lower95_pp",
                "upper95_pp",
                "signed_error_pp",
                "absolute_error_pp",
                "closer_across_interval",
            ],
        ),
        (
            "stability.csv",
            [
                "analysis",
                "held_out",
                "source_forecast",
                "removed_disease",
                "removed_family",
                "multiplier",
            ],
        ),
        (
            "accuracy.csv",
            [
                "analysis",
                "held_out",
                "method",
                "comparisons",
                "source_families",
                "mae_pp",
                "rmse_pp",
            ],
        ),
    ]
    for (filename, columns), rows in zip(specs, outputs, strict=True):
        table(HERE / filename, columns, rows, args.write)


if __name__ == "__main__":
    main()
