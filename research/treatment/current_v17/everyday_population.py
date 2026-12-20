"""Match short eligibility notes to the exact protocol, intervention and study arm."""

import argparse
import json
from pathlib import Path

import pandas as pd

from everyday_collect import study
from everyday_screen import OUT, D, read, save, stamp


def entry(doc, index, label):
    groups = doc["protocolSection"]["armsInterventionsModule"]["armGroups"]
    g = groups[index - 1]
    if g["label"] != label:
        raise ValueError("Changed arm")
    return " | ".join(c for c in [label, *g.get("interventionNames", [])] if c)


def run(root, cache, check):
    roster = read(OUT / "protocols.csv")
    notes = read(OUT.parent / "everyday_people.csv")
    if not notes.trial.equals(roster.trial) or not notes.trial.is_unique:
        raise ValueError("Missing review")
    records = []
    for row, note in zip(roster.itertuples(), notes.to_dict("records"), strict=True):
        p = root / D / (row.trial + ".json")
        if stamp(p) != row.protocol_sha256:
            raise ValueError("Wrong protocol")
        a = json.loads(p.read_bytes())
        e = study(cache, row.trial)["protocolSection"]["eligibilityModule"]
        records.append(
            dict(
                **note,
                drug=row.drug,
                sex=e.get("sex", ""),
                minimum_age=e.get("minimumAge", ""),
                maximum_age=e.get("maximumAge", ""),
                protocol_condition=row.condition,
                assigned=entry(a, row.active, row.active_label),
                comparator=entry(a, row.control, row.control_label),
                protocol="https://clinicaltrials.gov/study/"
                + row.trial
                + "#participation-criteria",
            )
        )
    table = pd.DataFrame(records)
    if table.population.eq("").any() or (D == "copd" and table.smoking.eq("").any()):
        raise ValueError("Incomplete population review")
    save("population.csv", table, check)
    print(
        D,
        len(table),
        "protocols. Smoking unclear",
        table.smoking.eq("Unclear").sum(),
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("protocols", type=Path)
    p.add_argument("cache", type=Path)
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    run(a.protocols, a.cache, a.check)
