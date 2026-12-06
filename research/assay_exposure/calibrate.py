"""Measure how often a frozen functional forecast supports an assay decision."""

import csv
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ASSAY = ROOT.parent / "functional_transfer"
METHODS = ("identity", "median", "ridge", "primary", "challenger")


def measurements(filename):
    with (ASSAY / filename).open(newline="") as stream:
        rows = [row for row in csv.DictReader(stream) if row["eligible"] == "True"]
    keys = {(r["compound"], r["point"]) for r in rows}
    if not rows or len(keys) != len(rows):
        raise ValueError(f"empty or duplicated eligible rows in {filename}")
    for row in rows:
        for column in (*METHODS, "target"):
            row[column] = float(row[column])
            if not math.isfinite(row[column]):
                raise ValueError(f"invalid {column} in {filename}")
    return rows


def radius(scores, coverage):
    rank = ((len(scores) + 1) * coverage + 99) // 100
    return sorted(scores)[rank - 1] if rank <= len(scores) else math.inf


def evaluate(rows, calibration, method, decision, *, panel, coverage):
    details = []
    for row in rows:
        compound = row["compound"]
        errors = [error for name, error in calibration.items() if name != compound]
        width = radius(errors, coverage)
        prediction = row[method]
        lo, hi = prediction - width, prediction + width
        threshold = decision["threshold"]
        if decision["favorable"] == "higher":
            passes, fails, observed = (
                lo >= threshold,
                hi < threshold,
                row["target"] >= threshold,
            )
        elif decision["favorable"] == "lower":
            passes, fails, observed = (
                hi <= threshold,
                lo > threshold,
                row["target"] <= threshold,
            )
        else:
            raise ValueError("unknown cutoff direction")
        call = "pass" if passes else "fail" if fails else "measure"
        details.append(
            dict(
                panel=panel,
                coverage_percent=coverage,
                method=method,
                compound=compound,
                point=row["point"],
                n_calibration=len(errors),
                prediction=prediction,
                lower=lo,
                upper=hi,
                observed=row["target"],
                call=call,
                observed_pass=observed,
                covered=lo <= row["target"] <= hi,
            )
        )
    return details


def save(filename, rows):
    with (ROOT / filename).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    k: format(v, ".10g") if isinstance(v, float) else v
                    for k, v in row.items()
                }
            )


def main():
    decision = json.loads((ASSAY / "decision.json").read_text())
    cases = measurements("scored_forecasts.csv")
    panels = [("leave_one_compound_out", 75, cases)]
    widths, details, counts = [], [], []
    for method in METHODS:
        maxima = {}
        for row in cases:
            name = row["compound"]
            maxima[name] = max(maxima.get(name, 0), abs(row["target"] - row[method]))
        for coverage in (80, 90):
            widths.append(
                dict(
                    method=method,
                    coverage_percent=coverage,
                    n_compounds=len(maxima),
                    radius=radius(list(maxima.values()), coverage),
                )
            )
        for panel, coverage, rows in panels:
            checked = evaluate(
                rows, maxima, method, decision, panel=panel, coverage=coverage
            )
            details.extend(checked)
            failures = {r["compound"] for r in checked if not r["covered"]}
            n_drugs = len({r["compound"] for r in checked})
            counts.append(
                dict(
                    panel=panel,
                    coverage_percent=coverage,
                    method=method,
                    compounds=n_drugs,
                    covered_compounds=n_drugs - len(failures),
                    points=len(checked),
                    covered_points=sum(r["covered"] for r in checked),
                    passes=sum(r["call"] == "pass" for r in checked),
                    fails=sum(r["call"] == "fail" for r in checked),
                    deferred=sum(r["call"] == "measure" for r in checked),
                    false_passes=sum(
                        r["call"] == "pass" and not r["observed_pass"] for r in checked
                    ),
                    false_fails=sum(
                        r["call"] == "fail" and r["observed_pass"] for r in checked
                    ),
                )
            )
    save("radii.csv", widths)
    save("decisions.csv", details)
    save("validation.csv", counts)


if __name__ == "__main__":
    main()
