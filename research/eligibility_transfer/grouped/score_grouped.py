"""Score source fidelity and control-calibrated risk forecasts in each external study."""

import argparse
import csv
import hashlib
import io
import json
import sys
from math import sqrt
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
from evaluate import model_ratio, observed_difference, read_trial


def trial_summary(path):
    arms = read_trial(path)
    with path.open() as stream:
        trial = next(csv.DictReader(stream))["trial"]
    return trial, [e / n for e, n in arms], observed_difference(*arms)


def render(header, rows):
    buf = io.StringIO(newline="")
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(header)
    for row in rows:
        writer.writerow(
            [
                "" if v is None else f"{v:.8f}" if isinstance(v, float) else v
                for v in row
            ]
        )
    return buf.getvalue()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    source = ROOT.parent / "source.csv"
    _, (sc, sa), _ = trial_summary(source)
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    if sc == 0 or sc == sa:
        raise ValueError(
            "Relative source risk and source fidelity require nonzero reference values"
        )
    methods = {
        "no effect": 1.0,
        "source counts": sa / sc,
        "half log ratio": sqrt(sa / sc),
    }
    fidelity = []
    for setting in ("primary", "challenger"):
        records = [
            json.loads((ROOT / f"{setting}-{seed}.json").read_text())
            for seed in (22, 251)
        ]
        for seed, record in zip((22, 251), records, strict=True):
            if (
                record["source_sha256"],
                record["seed"],
                record["setting"],
                record["group_size"],
                record["draw_count"],
            ) != (digest, seed, setting, 16, 4096):
                raise ValueError("Incompatible model record")
        for label in ("binary hard", "binary continuous", "grouped continuous"):
            risks = []
            for record in records:
                block = record["grouped" if label == "grouped continuous" else "binary"]
                if label == "binary hard":
                    control, active = [
                        v / record["draw_count"] for v in block["hard_hits"]
                    ]
                else:
                    control, active = block["continuous_arm_means"]
                risks.append((control, active))
                diff = active - control
                recovery = diff / (sa - sc)
                fidelity.append(
                    (
                        setting,
                        record["seed"],
                        label,
                        control,
                        active,
                        diff,
                        sa - sc,
                        recovery,
                        0.5 <= recovery <= 1.5,
                    )
                )
            control, active = map(mean, zip(*risks, strict=True))
            if label == "binary hard":
                ratio = model_ratio(setting)
            else:
                ratio = active / control if control > 0 else None
            methods[f"{setting} {label}"] = ratio

    scores = []
    observed = []
    for path in (ROOT.parent / "external.csv", ROOT / "second_trial.csv"):
        trial, (c, a), (diff, lo, hi) = trial_summary(path)
        observed.append((trial, 1000 * c, 1000 * a, 1000 * diff, 1000 * lo, 1000 * hi))
        for method, ratio in methods.items():
            predicted = None if ratio is None else min(1.0, c * ratio)
            scores.append(
                (
                    trial,
                    method,
                    ratio,
                    None if predicted is None else 1000 * predicted,
                    1000 * a,
                    None if predicted is None else 1000 * abs(predicted - a),
                )
            )
    tables = {
        "source_fidelity.csv": render(
            [
                "setting",
                "seed",
                "representation",
                "control_risk",
                "intervention_risk",
                "model_difference",
                "observed_difference",
                "fraction_recovered",
                "passes_source_rule",
            ],
            fidelity,
        ),
        "external_scores.csv": render(
            [
                "trial",
                "method",
                "risk_ratio",
                "predicted_per_1000",
                "observed_per_1000",
                "absolute_error_per_1000",
            ],
            scores,
        ),
        "trial_effects.csv": render(
            [
                "trial",
                "control_per_1000",
                "intervention_per_1000",
                "difference_per_1000",
                "lo95",
                "hi95",
            ],
            observed,
        ),
    }
    for filename, data in tables.items():
        path = ROOT / filename
        if args.write:
            path.write_text(data)
        elif path.read_text() != data:
            raise ValueError(f"Scored data differ in {filename}")
    print(
        f"Verified {len(fidelity)} source contrasts and {len(scores)} external forecasts"
    )


if __name__ == "__main__":
    main()
