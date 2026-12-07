"""Recreate the anonymous fold-by-arm counts from a checksum-verified source."""

import argparse
import csv
import hashlib
import io
import json
import math
from collections import Counter
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent
TRIAL = json.loads((ROOT / "trial.json").read_text())
# All legal instrument scores are nonnegative. Keep death below every living score.
DEAD = -100


def participant_rows(payload):
    import tempfile

    import pyreadstat

    with tempfile.NamedTemporaryFile(suffix=".sav") as tmp:
        tmp.write(payload)
        tmp.flush()
        frame, _ = pyreadstat.read_sav(
            tmp.name, usecols=["participant", "group_2", "six_post_dd_figures"]
        )
    for identity, arm, score in frame[
        ["participant", "group_2", "six_post_dd_figures"]
    ].itertuples(index=False, name=None):
        if arm not in (0, 1):
            raise ValueError("Unrecognized treatment assignment")
        if math.isnan(score):
            yield identity, int(arm), "unknown", DEAD, TRIAL["limit"]
        else:
            if not float(score).is_integer():
                raise ValueError("Invalid figure score")
            yield identity, int(arm), "score", int(score), int(score)


# Randomized early withdrawals absent from the deposited data, by arm.
UNLINKED = [2, 3]


def assigned_rows(payload):
    """Yield the original arm-stratified fold and endpoint for each allocation."""
    if hashlib.sha256(payload).hexdigest() != TRIAL["sha256"]:
        raise ValueError("Source checksum differs")
    groups = [[], []]
    seen = set()
    for identity, arm, status, low, high in participant_rows(payload):
        if identity is None or str(identity).strip() in ("", "nan") or identity in seen:
            raise ValueError("Missing or repeated participant code")
        seen.add(identity)
        if not DEAD <= low <= high <= TRIAL["limit"] or (status == "score" and low < 0):
            raise ValueError("Outcome outside instrument range")
        key = hashlib.sha256(
            ("participant-comparisons-v1:" + str(identity).strip()).encode()
        ).digest()
        groups[arm].append((key, identity, status, low, high))
    for arm, group in enumerate(groups):
        if len(group) + UNLINKED[arm] != TRIAL["n"][arm]:
            raise ValueError("Participant count differs from the randomized allocation")
        for index, (_, identity, status, low, high) in enumerate(sorted(group)):
            yield identity, index % 2, arm, status, low, high
        for _ in range(UNLINKED[arm]):
            yield None, -1, arm, "unknown", DEAD, TRIAL["limit"]


def extract(payload):
    counts = Counter(
        (fold, arm, status, low, high)
        for _, fold, arm, status, low, high in assigned_rows(payload)
    )
    stream = io.StringIO()
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(["fold", "arm", "status", "low", "high", "count"])
    writer.writerows([*key, n] for key, n in sorted(counts.items()))
    return stream.getvalue()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source", type=Path, help="Local copy of the original public source"
    )
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    if args.source:
        payload = args.source.read_bytes()
    else:
        response = requests.get(TRIAL["url"], timeout=90)
        response.raise_for_status()
        payload = response.content
    content = extract(payload)
    path = ROOT / "cohort.csv"
    if args.write:
        path.write_text(content)
    elif path.read_text() != content:
        raise ValueError("Counts differ from cohort.csv")
