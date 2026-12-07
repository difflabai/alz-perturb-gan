"""Prepare one training histogram per published cohort, keeping trials separate."""

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SOURCES = ("new_york", "netherlands")
ARMS = ("control", "counseling")


def archive(path, data, write=False):
    content = json.dumps(data, indent=2, allow_nan=False) + "\n"
    if write:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)
    elif path.read_text() != content:
        raise ValueError(f"Archive differs: {path.name}")


def histograms(trial):
    result = {}
    for arm in ARMS:
        row = trial[arm]
        unplaced = row["randomized"] - row["placed"]
        died = row["died_without_placement"]
        if not 0 <= died <= unplaced <= row["randomized"]:
            raise ValueError("Inconsistent first-event counts")
        result[arm] = {
            "without_recorded_placement": unplaced,
            "died_before_placement": died,
        }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    studies = json.loads((ROOT / "studies.json").read_text())
    for source in SOURCES:
        archive(
            ROOT / "training" / f"{source}.json",
            histograms(studies[source]),
            args.write,
        )
