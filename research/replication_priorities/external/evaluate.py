"""Evaluate archived forecasts against external clinical cohorts."""
import argparse
import csv
import io
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def read(name):
    with (ROOT / name).open(newline="") as source:
        return list(csv.DictReader(source))


def calculate():
    groups = {}
    for row in read("clinic.csv"):
        copies = int(row["e4_copies"])
        n, cases, symptomatic = groups.get(copies, (0, 0, 0))
        groups[copies] = (n+int(row["patients"]), cases+int(row["aria_e"]),
                          symptomatic+int(row["symptomatic_aria_e"]))
    n = sum(g[0] for g in groups.values())
    cases = sum(g[1] for g in groups.values())
    forecasts = {}
    for row in read("trial_forecasts.csv"):
        forecasts.setdefault(row["method"], {})[int(row["e4_copies"])] = float(row["predicted_active_pct"])/100
    by_group, scores = [], []
    for method, prediction in forecasts.items():
        expected = brier_total = concordance = 0.0
        for copies, (patients, events, symptomatic) in sorted(groups.items()):
            p = prediction[copies]
            if not 0 <= p <= 1 or not 0 <= symptomatic <= events <= patients:
                raise ValueError("Invalid event count or forecast")
            expected += patients*p
            brier_total += events*(1-p)**2 + (patients-events)*p**2
            for other, (other_n, other_events, _) in groups.items():
                credit = 1 if p > prediction[other] else 0.5 if p == prediction[other] else 0
                concordance += events*(other_n-other_events)*credit
            by_group.append(dict(method=method, e4_copies=copies, n=patients, aria_e=events,
                                 symptomatic_aria_e=symptomatic, observed_pct=100*events/patients,
                                 forecast_pct=100*p, expected_events=patients*p))
        # Sample moments of paired person-level Brier losses, computed from counts.
        total = squared = 0.0
        for copies, (patients, events, _) in groups.items():
            reference = forecasts["subgroup"][copies]
            for outcome, count in ((1, events), (0, patients-events)):
                difference = (prediction[copies]-outcome)**2 - (reference-outcome)**2
                total += count*difference
                squared += count*difference**2
        delta = total/n
        se = math.sqrt(max(0.0, (squared-n*delta**2) / (n*(n-1))))
        scores.append(dict(method=method, n=n, observed_events=cases, expected_events=expected,
                           brier=brier_total/n, auc=concordance/(cases*(n-cases)),
                           brier_minus_direct=delta, paired_low=delta-1.96*se,
                           paired_high=delta+1.96*se))
    return {"by_genotype.csv": by_group, "scores.csv": scores}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    for filename, rows in calculate().items():
        stream = io.StringIO(newline="")
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: f"{v:.9g}" if isinstance(v, float) else v for k, v in row.items()})
        result = stream.getvalue().encode()
        path = ROOT / filename
        if args.check:
            if path.read_bytes() != result:
                raise SystemExit(f"Output differs: {filename}")
        else:
            path.write_bytes(result)


if __name__ == "__main__":
    main()
