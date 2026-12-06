"""Tabulate the prespecified supplemental screens on actual participants."""

from pathlib import Path
import pandas as pd
from evaluate import tally, write

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / ".inputs"


def main():
    earlier = pd.read_csv(CACHE / "training.csv").set_index(
        "key", verify_integrity=True
    )
    later = pd.read_csv(CACHE / "outcomes.csv").set_index("key", verify_integrity=True)
    d = earlier.join(later[["value"]], validate="one_to_one")
    rules = []
    for cutoff in (1, 4, 7):
        rules.append(
            (
                f"ADCS-ADL loss >= {cutoff} at both visits",
                d["first"].lt(cutoff),
                d.value.ge(cutoff).where(d.value.notna()),
            )
        )
    rules.append(
        (
            "Any MMSE loss vs ADCS-ADL loss >= 4",
            d.companion.le(0),
            d.value.ge(4).where(d.value.notna()),
        )
    )
    rows = []
    for name, skip, outcome in rules:
        for label, group in [("full cohort", d), ("held out", d.loc[d.fold.eq(1)])]:
            ids = group.index
            rows.append(
                dict(panel=label, rule=name, **tally(outcome.loc[ids], skip.loc[ids]))
            )
    write(rows, "clinical_screens.csv")


if __name__ == "__main__":
    main()
