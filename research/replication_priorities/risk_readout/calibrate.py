"""Convert source-only draw summaries into risks for each treatment arm and subgroup."""

import argparse
import csv
import io
import json
from math import exp, isclose, log
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent


def read(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def table(path, columns, rows, write):
    output = io.StringIO(newline="")
    writer = csv.writer(output, lineterminator="\n")
    writer.writerow(columns)
    writer.writerows(rows)
    if write:
        path.write_text(output.getvalue())
    elif path.read_text() != output.getvalue():
        raise ValueError(f"{path.name} differs from the saved result")


def shifted_risks(probabilities, totals, events):
    floor = 0.5 / 8193
    bounded = [min(1 - floor, max(floor, p)) for p in probabilities]
    logits = [log(p / (1 - p)) for p in bounded]
    if not 0 < events < sum(totals):
        raise ValueError("Fitting a finite intercept requires events and nonevents")
    lo, hi = -60.0, 60.0
    for _ in range(80):
        offset = (lo + hi) / 2
        adjusted = [1 / (1 + exp(-v - offset)) for v in logits]
        expected = sum(n * p for n, p in zip(totals, adjusted, strict=True))
        if expected < events:
            lo = offset
        else:
            hi = offset
    if not isclose(expected, events, abs_tol=1e-8):
        raise ValueError("Intercept did not recover the source event count")
    return adjusted


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    source = read(ROOT / "development.csv")
    keys = [(r["subgroup"], r["arm"]) for r in source]
    n = [int(r["total"]) for r in source]
    events = [int(r["events"]) for r in source]
    direct = [e / t for e, t in zip(events, n, strict=True)]
    common = {
        g: sum(e for (k, _), e in zip(keys, events) if k == g)
        / sum(t for (k, _), t in zip(keys, n) if k == g)
        for g, _ in keys
    }
    methods = {
        "source subgroup": direct,
        "zero difference": [common[g] for g, _ in keys],
    }
    draws = read(ROOT / "draw_risks.csv")
    values = {
        (r["setting"], int(r["seed"]), r["subgroup"], r["arm"]): (
            float(r["hard"]),
            float(r["continuous"]),
        )
        for r in draws
    }
    spec = json.loads((ROOT.parent / "inputs/formulation.json").read_text())
    required = {
        (setting, seed, *key)
        for setting in spec["variants"]
        for seed in spec["seeds"]
        for key in keys
    }
    if set(values) != required or len(values) != len(draws):
        raise ValueError(
            "Draws must cover each source group, seed and setting exactly once"
        )
    if any(not 0 <= p <= 1 for pair in values.values() for p in pair):
        raise ValueError("Invalid source probability")
    for setting in spec["variants"]:
        for idx, label in enumerate(("hard", "continuous")):
            methods[f"{setting} {label}"] = [
                mean(values[setting, seed, *k][idx] for seed in spec["seeds"])
                for k in keys
            ]
        methods[f"{setting} calibrated"] = shifted_risks(
            methods[f"{setting} continuous"], n, sum(events)
        )
    rows = [
        (method, *k, f"{p:.12f}")
        for method, risks in methods.items()
        for k, p in zip(keys, risks, strict=True)
    ]
    table(
        ROOT / "forecasts.csv",
        ["method", "subgroup", "arm", "probability"],
        rows,
        args.write,
    )


if __name__ == "__main__":
    main()
