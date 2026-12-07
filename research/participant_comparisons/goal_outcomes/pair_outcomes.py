"""Pair the goal with the original arm, fold and score, releasing only counts."""

import argparse
import csv
import io
import json
import sys
from collections import Counter
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
from extract import TRIAL, assigned_rows, extract


def outcomes(payload):
    import math
    import tempfile

    import pyreadstat

    fields = ["participant", "Mean_simpleStrategies", "six_POST_Mean_simpleStrategies"]
    with tempfile.NamedTemporaryFile(suffix=".sav") as tmp:
        tmp.write(payload)
        tmp.flush()
        frame, _ = pyreadstat.read_sav(tmp.name, usecols=fields)
    for identity, baseline, final in frame[fields].itertuples(index=False, name=None):
        if math.isnan(baseline) or math.isnan(final):
            yield identity, -1, False, None
        else:
            if not (0 <= baseline <= 4 and 0 <= final <= 4):
                raise ValueError("Invalid strategy frequency")
            gain = round(final * 100) - round(baseline * 100)
            yield identity, int(gain >= 50), False, gain


def native_counts(values):
    return {
        "scored": len(values),
        "gain_at_least_0.25": sum(v >= 25 for v in values),
        "gain_at_least_0.50": sum(v >= 50 for v in values),
        "gain_at_least_1.00": sum(v >= 100 for v in values),
    }


def aggregate(payload):
    if extract(payload) != (ROOT.parent / "cohort.csv").read_text():
        raise ValueError(
            "The source no longer reproduces the original validation folds"
        )
    goals = {
        identity: (goal, uncertain, native)
        for identity, goal, uncertain, native in outcomes(payload)
    }
    counts = Counter()
    values = [[], []]
    for identity, fold, arm, status, low, high in assigned_rows(payload):
        goal, uncertain, native = (
            goals.pop(identity) if identity is not None else (-1, False, None)
        )
        if native is not None:
            values[arm].append(native)
        counts[fold, arm, status, low, high, goal, int(uncertain)] += 1
    if goals:
        raise ValueError("Unmatched goal outcomes")
    output = io.StringIO()
    writer = csv.writer(output, lineterminator="\n")
    writer.writerow(
        ["fold", "arm", "status", "low", "high", "goal", "uncertain_success", "count"]
    )
    writer.writerows([*keys, count] for keys, count in sorted(counts.items()))
    return {
        "paired_counts.csv": output.getvalue(),
        "native_counts.json": json.dumps(
            {
                label: native_counts(v)
                for label, v in zip(("control", "intervention"), values, strict=True)
            },
            indent=2,
        )
        + "\n",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    if args.source:
        payload = args.source.read_bytes()
    else:
        response = requests.get(TRIAL["url"], timeout=90)
        response.raise_for_status()
        payload = response.content
    for filename, content in aggregate(payload).items():
        path = ROOT / filename
        if args.write:
            path.write_text(content)
        elif path.read_text() != content:
            raise ValueError(f"Goal counts differ from {filename}")
