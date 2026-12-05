"""Reconstruct marginal treatment differences from the reported arm data."""

import csv
from math import hypot, sqrt
from pathlib import Path

HERE = Path(__file__).resolve().parent


def bounds(events, total):
    """Wilson 95% interval for one binomial proportion."""
    z = 1.959963984540054
    p = events / total
    denominator = 1 + z**2 / total
    center = (p + z**2 / (2 * total)) / denominator
    half = z * sqrt(p * (1 - p) / total + z**2 / (4 * total**2)) / denominator
    return center - half, center + half


def risks(row):
    values, sizes, count_based = [], [], []
    for arm in ("active", "comparator"):
        n = int(row[f"{arm}_n"])
        count, percent = row[f"{arm}_events"], row[f"{arm}_percent"]
        if n <= 0 or bool(count) == bool(percent):
            raise ValueError(f"expected one arm measure: {row['endpoint']}")
        p = int(count) / n if count else float(percent) / 100
        if not 0 <= p <= 1:
            raise ValueError(f"invalid risk: {row['endpoint']}")
        values.append(p)
        sizes.append(n)
        count_based.append(bool(count))
    if count_based[0] != count_based[1]:
        raise ValueError("arm reporting methods differ")
    return values, sizes, count_based[0]


def main():
    with (HERE / "arms.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    output = []
    for row in rows:
        (active, control), sizes, counts = risks(row)
        delta = active - control
        lower = upper = ""
        if counts:
            la, ua = bounds(int(row["active_events"]), sizes[0])
            lc, uc = bounds(int(row["comparator_events"]), sizes[1])
            lower = round(1000 * (delta - hypot(active - la, uc - control)), 2)
            upper = round(1000 * (delta + hypot(ua - active, control - lc)), 2)
        output.append(
            {
                "trial": row["trial"],
                "endpoint": row["endpoint"],
                "active": row["active"],
                "comparator": row["comparator"],
                "active_minus_comparator_per_1000": round(1000 * delta, 2),
                "lower95_per_1000": lower,
                "upper95_per_1000": upper,
            }
        )
    if not output:
        raise ValueError("no trial observations")
    with (HERE / "effects.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(output[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(output)


if __name__ == "__main__":
    main()
