"""Summarize absolute risks using each trial's reported analysis population."""

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "benefit_harm_transfer"))
from compare import difference


def main():
    source = pd.read_csv(ROOT / "counts.csv")
    rows = []
    for r in source.itertuples():
        delta, low, high = difference(r.active, r.active_n, r.control, r.control_n)
        rows.append(
            dict(
                trial=r.trial,
                outcome=r.outcome,
                active_per_1000=1000 * r.active / r.active_n,
                control_per_1000=1000 * r.control / r.control_n,
                difference_per_1000=1000 * delta,
                lower_95=1000 * low,
                upper_95=1000 * high,
            )
        )
    pd.DataFrame(rows).to_csv(ROOT / "clinical.csv", index=False, float_format="%.10g")


if __name__ == "__main__":
    main()
