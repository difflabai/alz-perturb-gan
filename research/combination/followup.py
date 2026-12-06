"""Reconcile the competing first events and withdrawals across the annual trial flow."""

import numpy as np
import pandas as pd
from forecast import counts
from regimen import ARMS, ROOT


def main():
    flow = pd.read_csv(ROOT / "annual_flow.csv")
    rows = []
    for arm in (*ARMS, "both"):
        events = flow.loc[flow.arm == arm].sort_values("year")
        n = counts(arm).sum()
        remaining = n
        cumulative = np.zeros(3, dtype=int)
        if events.year.tolist() != [1, 2, 3, 4]:
            raise ValueError("Missing or duplicate annual follow-up")
        for row in events.itertuples():
            exits = np.array(
                [row.placements, row.deaths_before_placement, row.withdrawals]
            )
            if row.at_risk != remaining or exits.min() < 0 or exits.sum() > remaining:
                raise ValueError("Annual risk set does not reconcile")
            remaining -= exits.sum()
            cumulative += exits
            placed, died, unknown = cumulative
            if row.year == 1 and not np.array_equal(
                [remaining, unknown, died, placed], counts(arm)
            ):
                raise ValueError("Year-one flow differs from the four-state table")
            rows.append(
                {
                    "arm": arm,
                    "year": row.year,
                    "assigned": n,
                    "placed": placed,
                    "died_before_placement": died,
                    "withdrawn": unknown,
                    "observed_in_community": remaining,
                    "community_lower": remaining / n,
                    "community_upper": (remaining + unknown) / n,
                }
            )
    pd.DataFrame(rows).to_csv(ROOT / "followup.csv", index=False, float_format="%.12g")


if __name__ == "__main__":
    main()
