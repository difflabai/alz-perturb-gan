"""Count linked functional outcomes and their between-arm uncertainty."""

import sys

import pandas as pd

from trial import DESIGN, ROOT, participants

sys.path.insert(0, str(ROOT.parent / "absolute_benefit"))
from score import risk_difference


def main():
    data = participants()
    events = {}
    for spec in DESIGN["events"]:
        condition = pd.Series(True, index=data.index)
        for term in spec["all"]:
            value = data[term["column"]]
            if "subtract" in term:
                value = value - data[term["subtract"]]
            threshold = term["threshold"]
            condition &= {"eq": value.eq, "ge": value.ge, "gt": value.gt}[term["op"]](
                threshold
            )
        events[spec["outcome"]] = condition
    comparisons = [(a, "control") for a in sorted(set(data.arm) - {"control"})]
    if "multilevel" in set(data.arm):
        comparisons.append(("multilevel", "partial"))
    rows = []
    for a, c in comparisons:
        for name, event in events.items():
            active, control = event[data.arm.eq(a)], event[data.arm.eq(c)]
            counts = (int(active.sum()), len(active), int(control.sum()), len(control))
            lo, diff, hi = 100 * risk_difference(*counts)
            rows.append(
                dict(
                    active=a,
                    comparator=c,
                    endpoint=name,
                    active_events=counts[0],
                    active_n=counts[1],
                    control_events=counts[2],
                    control_n=counts[3],
                    difference_per100=diff,
                    lower95=lo,
                    upper95=hi,
                )
            )
    pd.DataFrame(rows).to_csv(ROOT / "events.csv", index=False, float_format="%.12g")


if __name__ == "__main__":
    main()
