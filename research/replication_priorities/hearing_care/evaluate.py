"""Illustrate equal-capacity hearing intervention using the ACHIEVE interaction."""

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from clinical_events.evaluate import read, table
from regimen_decisions.evaluate import fmt


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--write", action="store_true")
    write = cli.parse_args().write
    high_share = 0.25
    rows = []
    for outcome in read(HERE / "effects.csv"):
        low = float(outcome["lower_three_quartiles_effect"])
        delta = float(outcome["interaction"])
        high = low + delta
        # At one invitation in four, targeting replaces only the invitations
        # that an unselected rule would otherwise give the lower three quartiles.
        scale = high_share * (1 - high_share)
        unselected = high_share * (low + high_share * delta)
        targeted = high_share * high
        rows.append(
            [
                outcome["outcome"],
                *map(
                    fmt,
                    (
                        low,
                        high,
                        unselected,
                        targeted,
                        scale * delta,
                        scale * float(outcome["interaction_lower95"]),
                        scale * float(outcome["interaction_upper95"]),
                    ),
                ),
            ]
        )
    table(
        HERE / "allocation.csv",
        [
            "outcome",
            "lower_band_effect",
            "upper_band_effect",
            "mean_gain_unselected",
            "mean_gain_targeted",
            "targeted_minus_unselected",
            "conditional_lower95",
            "conditional_upper95",
        ],
        rows,
        write,
    )


if __name__ == "__main__":
    main()
