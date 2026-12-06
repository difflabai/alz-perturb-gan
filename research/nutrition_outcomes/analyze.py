"""Run a nutrition trial fit, freeze predictions, or score published counts."""

import argparse
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "treatment_timing"))
from forecast import evaluate, freeze, read, write
from train import FORMULATION, model_risks


def weighted_scores(*, forecasts="frozen.csv", output="weighted_scores.csv"):
    outcomes = {r["setting"]: r for r in read("effects.csv", study=ROOT)}
    design = json.loads((ROOT / "design.json").read_text())
    arms = {design["active"]: "active", design["comparator"]: "control"}
    results = {}
    for row in read(forecasts, study=ROOT):
        key = row["setting"], row["model"]
        counts = outcomes[key[0]]
        prefix = arms[row["arm"]]
        k = int(counts[f"{prefix}_interval_events"])
        n = int(counts[f"{prefix}_interval_n"])
        p = float(row["interval_probability"])
        brier = k * (1 - p) ** 2 + (n - k) * p**2
        p = min(max(p, 1e-12), 1 - 1e-12)
        loss = -k * math.log(p) - (n - k) * math.log1p(-p)
        size, squared, logarithmic = results.get(key, (0, 0, 0))
        results[key] = size + n, squared + brier, logarithmic + loss
    rows = [
        {
            "setting": setting,
            "model": model,
            "denominator": size,
            "brier": squared / size,
            "log_loss": logarithmic / size,
        }
        for (setting, model), (size, squared, logarithmic) in results.items()
    ]
    write(output, rows, study=ROOT)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="stage", required=True)
    fit = commands.add_parser("fit")
    fit.add_argument("variant", choices=FORMULATION["variants"])
    fit.add_argument("seed", type=int, choices=FORMULATION["seeds"])
    commands.add_parser("freeze")
    commands.add_parser("score")
    args = parser.parse_args()
    if args.stage == "fit":
        model_risks(args.variant, args.seed, False, study=ROOT)
    elif args.stage == "freeze":
        freeze(study=ROOT)
    else:
        evaluate(study=ROOT)
        weighted_scores()
