"""Compare archived whole-trial predictions with published subgroup results."""
import argparse
import csv
import io
from pathlib import Path

HERE = Path(__file__).resolve().parent
METHODS = ("anchor", "no_effect", "gaussian", "empirical", "primary", "challenger")


def read(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def forecasts():
    return {r["drug"]: {m: float(r[m]) for m in METHODS}
            for r in read(HERE.parent / "inputs/forecasts.csv")}


def calculate():
    models = forecasts()
    output, contrasts = [], []
    groups = {}
    for row in read(HERE / "observed.csv"):
        drug, group = row["drug"], row["group"]
        value, low, high = (float(row[k]) for k in ("cdr_sb_averted", "lower95", "upper95"))
        groups[drug, group] = value, low, high
        for method, effect in models[drug].items():
            predicted = effect * int(row["weeks"]) / 78
            output.append(dict(trial=row["trial"], group=group, method=method, observed=value,
                               predicted=predicted, absolute_error=abs(predicted-value)))
    for drug in sorted({d for d, _ in groups}):
        female, male = groups[drug, "female"], groups[drug, "male"]
        # Two marginal 95% intervals jointly cover with probability at least 90%.
        contrasts.append(dict(drug=drug, female_minus_male=female[0]-male[0],
                              lower_joint90=female[1]-male[2], upper_joint90=female[2]-male[1]))
    return {"comparison.csv": output, "contrasts.csv": contrasts}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    for name, rows in calculate().items():
        buffer = io.StringIO(newline="")
        writer = csv.DictWriter(buffer, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: f"{v:.8g}" if isinstance(v, float) else v for k, v in row.items()})
        target = HERE / name
        result = buffer.getvalue().encode()
        if args.check:
            if result != target.read_bytes():
                raise SystemExit(f"Output differs: {name}")
        else:
            target.write_bytes(result)


if __name__ == "__main__":
    main()
