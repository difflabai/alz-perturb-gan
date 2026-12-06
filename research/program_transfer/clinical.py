"""Contrast risks relevant to interpreting the additional clinical trial pair."""

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "absolute_benefit"))
from score import risk_difference


def adverse_risks(row):
    if "adverse_risks" in row:
        return row["adverse_risks"]
    a, n, c, m = row["events"]
    if row["direction"] == 1:
        return (n - a) / n, (m - c) / m
    return a / n, c / m


def main():
    index = json.loads((ROOT / "index.json").read_text())["programs"]
    later = json.loads((ROOT / "later.json").read_text())
    extra = json.loads((ROOT / "clinical_inputs.json").read_text())
    key = extra["key"]
    source = next(row for row in index if row["key"] == key)
    target = next(row for row in later if row["key"] == key)
    p, q = adverse_risks(source)
    active, control = adverse_risks(target)
    # The later placebo risk enters these descriptive comparisons only after scoring.
    transports = {"constant absolute reduction": control - (q - p),
                  "constant adverse risk ratio": control * p / q}
    rows = [dict(assumption=name, earlier_active=p, earlier_control=q,
                 later_control=control, implied_later_active=risk, feasible=0 <= risk <= 1,
                 observed_later_active=active)
            for name, risk in transports.items()]
    pd.DataFrame(rows).to_csv(ROOT / "transport.csv", index=False, float_format="%.12g")
    contrasts = []
    for row in extra["outcomes"]:
        if "events" in row:
            # All listed events represent an adverse outcome.
            lower, effect, upper = (-100 * risk_difference(*row["events"]))[::-1]
        else:
            a, c = row["percent"]
            effect, lower, upper = c - a, None, None
        contrasts.append(dict(study=row["study"], outcome=row["outcome"],
                              fewer_per100=effect, lower95=lower, upper95=upper,
                              source=row["source"]))
    pd.DataFrame(contrasts).to_csv(ROOT / "clinical.csv", index=False, float_format="%.12g")


if __name__ == "__main__":
    main()
