"""Calculate required target-tissue enrichment under stated medium assumptions."""

import argparse
import csv
import io
import math
from itertools import product
from pathlib import Path

HERE = Path(__file__).resolve().parent


def read(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def calculate(model_sensitivity=False):
    clinical = {r["context"]: r for r in read(HERE.parent / "circulating.csv")}
    endpoints = read(HERE.parent / "cell_assay.csv")
    for test in read(HERE / "binding_context.csv"):
        source = clinical[test["context"]]
        total = (
            float(source["total_ug_per_ml"]) * 1000 / float(source["parent_g_per_mol"])
        )
        plasma = [float(test[key]) for key in ("plasma_fu_low", "plasma_fu_high")]
        if test["assumption"] == "albumin_dilution":
            d = float(test["serum_fraction"]) * 338 / 600
            # Couple medium and plasma at each endpoint of the same measured range.
            pairs = [(p, 1 / (1 + d * (1 / p - 1))) for p in plasma]
        elif test["assumption"] == "independent_matrices":
            medium = [float(test[key]) for key in ("medium_fu_low", "medium_fu_high")]
            pairs = list(product(plasma, medium))
        else:
            raise ValueError("Unknown medium assumption")
        if total <= 0 or any(not 0 < x <= 1 for pair in pairs for x in pair):
            raise ValueError("Invalid concentration or free fraction")
        scenarios = [(test["scenario"], pairs)]
        if model_sensitivity:
            scenarios = []
            for model in read(HERE / "case_forecast.csv"):
                if model["drug"] != source["drug"]:
                    raise ValueError("Different model and clinical identity")
                model_fu = float(model["predicted_plasma_fu"])
                d = float(model["serum_fraction"]) * 338 / 600
                medium_fu = 1 / (1 + d * (1 / model_fu - 1))
                scenarios.append(
                    (
                        test["scenario"] + "_" + model["method"],
                        [(p, medium_fu) for p in plasma],
                    )
                )
        for scenario, pairs in scenarios:
            yield from endpoint_rows(test["context"], scenario, pairs, total, endpoints)


def endpoint_rows(context, scenario, pairs, total, endpoints):
    for endpoint in endpoints:
        nominal = float(endpoint["nominal_uM"])
        if not math.isfinite(nominal) or nominal <= 0:
            raise ValueError("Invalid nominal concentration")
        free = [total * p for p, m in pairs]
        media = [m for p, m in pairs]
        required = [nominal * m / (total * p) for p, m in pairs]
        allowable = [v / nominal for v in free]
        yield [
            context,
            scenario,
            endpoint["endpoint"],
            *[
                f"{n:.6f}"
                for n in (
                    min(free),
                    max(free),
                    min(media),
                    max(media),
                    min(required),
                    max(required),
                    min(allowable),
                    max(allowable),
                )
            ],
        ]


def check_model_inputs(path):
    inputs = read(HERE / "case_forecast.csv")
    (drug,) = {r["drug"] for r in inputs}
    (shared,) = [r for r in read(path) if r["drug"] == drug]
    if {r["method"] for r in inputs} != {"primary", "forest", "ridge"} or len(
        inputs
    ) != 3:
        raise ValueError("Expected three shared case estimates")
    if any(
        float(shared[r["method"]]) != float(r["predicted_plasma_fu"]) for r in inputs
    ):
        raise ValueError("Local forecasts differ from the shared benchmark")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--write", action="store_true")
    cli.add_argument(
        "--verify-models", type=Path, help="Shared medium/predicted_plasma.csv"
    )
    args = cli.parse_args()
    if args.verify_models:
        check_model_inputs(args.verify_models)
    for model_sensitivity, name in [
        (False, "required_partition.csv"),
        (True, "model_sensitivity.csv"),
    ]:
        verify_table(name, model_sensitivity, args.write)


def verify_table(name, model_sensitivity, write):
    out = io.StringIO(newline="")
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(
        [
            "context",
            "scenario",
            "endpoint",
            "free_circulating_low_uM",
            "free_circulating_high_uM",
            "medium_fu_low",
            "medium_fu_high",
            "required_Kpuu_low",
            "required_Kpuu_high",
            "break_even_medium_fu_low_at_Kpuu_1",
            "break_even_medium_fu_high_at_Kpuu_1",
        ]
    )
    writer.writerows(calculate(model_sensitivity))
    path = HERE / name
    if write:
        path.write_text(out.getvalue())
    elif path.read_text() != out.getvalue():
        raise ValueError("Conditional target-exposure requirements differ")


if __name__ == "__main__":
    main()
