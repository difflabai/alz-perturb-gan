"""Project the two randomized trial arms into separate training files."""

import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main():
    with (ROOT / "source.csv").open() as stream:
        reader = csv.DictReader(stream)
        fields = reader.fieldnames
        rows = list(reader)
    if [row["arm"] for row in rows] != ["active", "control"]:
        raise ValueError(
            "Expected exactly one active arm and one control arm in that order"
        )
    for row in rows:
        n, e = int(row["total"]), int(row["events"])
        if n < 2 or not 0 <= e <= n:
            raise ValueError("Invalid binary counts")
        with (ROOT / (row["arm"] + ".csv")).open("w") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
            writer.writeheader()
            writer.writerow(row)


if __name__ == "__main__":
    main()
