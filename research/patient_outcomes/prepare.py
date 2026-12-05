"""Construct arm contrasts, then split whole estimable trials by their fixed IDs."""

import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent


def contrasts(frame):
    if "effect" in frame:
        frame["se"] = (frame.high - frame.low) / 3.92
        return frame, frame.iloc[:0].assign(reason="")
    both_zero = (frame.events == 0) & (frame.control_events == 0)
    excluded = frame[both_zero].assign(reason="double-zero events")
    rows = frame[~both_zero].copy()
    a, n, c, m = (
        rows[key] for key in ["events", "total", "control_events", "control_total"]
    )
    if (
        (a > n).any()
        or (c > m).any()
        or (rows[["events", "control_events"]] < 0).any().any()
    ):
        raise ValueError("impossible event count")
    half = 0.5 * ((a == 0) | (a == n) | (c == 0) | (c == m))
    a, n, c, m = a + half, n + 2 * half, c + half, m + 2 * half
    rows["effect"] = np.log((a / n) / (c / m))
    rows["se"] = np.sqrt(1 / a - 1 / n + 1 / c - 1 / m)
    rows["low"] = rows.effect - 1.96 * rows.se
    rows["high"] = rows.effect + 1.96 * rows.se
    return rows, excluded


def main():
    raw = pd.read_csv(ROOT / "trials.csv")
    rows, excluded = contrasts(raw)
    ordered = sorted(
        set(rows.study),
        key=lambda s: hashlib.sha256(
            ("difflab-patient-v17/1/" + s).encode()
        ).hexdigest(),
    )
    test = ordered[: math.ceil(len(ordered) / 3)]
    hold = rows.study.isin(test)
    for name, frame in [
        ("development", rows[~hold]),
        ("reserved", rows[hold]),
        ("excluded", excluded),
    ]:
        frame.to_csv(ROOT / (name + ".csv"), index=False)
    split = {"fit": sorted(set(rows[~hold].study)), "reserved": test}
    (ROOT / "split.json").write_text(
        json.dumps(split, indent=2, ensure_ascii=False) + "\n"
    )


if __name__ == "__main__":
    main()
