"""Rebuild the public repeat and partial-result tables at the revised limits."""

import argparse
import sys
import tempfile
from collections import Counter
from pathlib import Path

from common import TREATMENT as ROOT
from common import lab, save
from common import load as read

sys.path.insert(0, str(ROOT / "quality"))
sys.path.insert(0, str(ROOT / "first_result"))
import first
import repeat


def run(check):
    first.verify()
    rows = lab.index(read("current.csv"))
    before = lab.index(lab.read("plasma_review/current.csv"))
    changes = lab.index(read("updates.csv"))
    if (
        set(rows) != set(before)
        or {k for k, r in rows.items() if before[k] != r} != changes.keys()
    ):
        raise ValueError("Unexpected change")
    if {k for k, r in rows.items() if r["result"] == "Too little data"} != {
        r["key"] for r in read("gaps.csv")
    }:
        raise ValueError("Current gaps")
    for k, d in changes.items():
        if rows[k]["result"] != d["result"] or rows[k]["reference"] != d["source"]:
            raise ValueError("Review results")
    active = {k: r for k, r in rows.items() if r["gap"] != "material"}
    profiles = first.profiles()
    primary, partial, pairs = first.replay(active, profiles)
    singles = first.index(partial)
    plans = first.schedule(active, profiles, singles, folder=ROOT / "exposure_gaps")
    picks, _ = first.ranking()
    limits, slots = first.bounds(picks, rows, singles, first.index(plans))
    if {r["key"] for r in read("partial.csv")} != changes.keys() & singles.keys():
        raise ValueError("Single reading")

    def write_to(path, rows):
        path.write_text(first.audit.dump(rows))

    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        for filename, items in [
            ("slots", slots),
            ("partial", partial),
            ("pairs", pairs),
            ("active", list(active.values())),
        ]:
            write_to(folder / (filename + ".csv"), items)
        full = repeat.load()
        quality, _, _ = repeat.review(
            {k: full[k] for k in active},
            current=folder / "active.csv",
            plans_file=ROOT / "exposure_gaps/measurements.csv",
            evidence=folder,
        )
    if any(
        r["key"] in changes and changes[r["key"]]["repeat_check"] != r["repeat_check"]
        for r in quality
    ):
        raise ValueError("New plate check")
    for f, records in (
        ("repeat_status", quality),
        ("single_status", partial),
        ("pairs", pairs),
        ("model_bounds", limits),
        ("choices", slots),
    ):
        save(f + ".csv", records, check)
    print(
        "Rechecked",
        len(primary),
        sum(r["lower_saved"] for r in primary),
        Counter(r["repeat_check"] for r in quality),
        Counter(r["current"] for r in partial),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--write", action="store_true")
    run(not p.parse_args().write)
