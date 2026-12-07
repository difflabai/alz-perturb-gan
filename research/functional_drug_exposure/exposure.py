"""Compare a nominal functional concentration with measured and model-based free circulating exposure."""

import argparse
import csv
import io
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent


def read(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--write", action="store_true")
    cli.add_argument(
        "--verify-models", type=Path, help="Shared benchmark case_estimates.csv"
    )
    args = cli.parse_args()
    samples = read(HERE / "circulating.csv")
    endpoints = read(HERE / "cell_assay.csv")
    models = read(HERE / "case_models.csv")
    if len({r["drug"] for r in samples + models}) != 1:
        raise ValueError("The clinical and model chemical identities must agree")
    if args.verify_models:
        expected = [
            row for row in read(args.verify_models) if row["drug"] == samples[0]["drug"]
        ]
        if models != expected:
            raise ValueError("Local case forecasts differ from the shared benchmark")
    (primary,) = [r for r in models if r["method"] == "primary"]
    output = io.StringIO(newline="")
    writer = csv.writer(output, lineterminator="\n")
    writer.writerow(
        [
            "context",
            "endpoint",
            "total_uM",
            "free_low_uM",
            "free_high_uM",
            "nominal_to_free_ratio_min",
            "nominal_to_free_ratio_max",
            "model_free_uM",
            "nominal_over_model_free_fold",
        ]
    )
    for s in samples:
        total = 1000 * float(s["total_ug_per_ml"]) / float(s["parent_g_per_mol"])
        low, high = float(s["measured_fu_low"]), float(s["measured_fu_high"])
        model = float(primary["predicted_fu"])
        if not (
            0 < low <= high <= 1
            and 0 < model <= 1
            and math.isfinite(total)
            and total > 0
        ):
            raise ValueError("Invalid concentration or unbound fraction")
        for endpoint in endpoints:
            nominal = float(endpoint["nominal_uM"])
            if not (math.isfinite(nominal) and nominal > 0):
                raise ValueError("Invalid assay concentration")
            values = [
                total,
                total * low,
                total * high,
                nominal / (total * high),
                nominal / (total * low),
                total * model,
                nominal / (total * model),
            ]
            writer.writerow(
                [s["context"], endpoint["endpoint"], *[f"{v:.6f}" for v in values]]
            )
    path = HERE / "exposure.csv"
    if args.write:
        path.write_text(output.getvalue())
    elif path.read_text() != output.getvalue():
        raise ValueError("Exposure table differs from the source inputs")


if __name__ == "__main__":
    main()
