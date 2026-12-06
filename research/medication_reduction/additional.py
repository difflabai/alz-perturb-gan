"""Summarize the specified secondary comparisons with unadjusted score intervals."""

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "benefit_harm_transfer"))
from compare import difference


def main():
    source = pd.read_csv(ROOT / "secondary_counts.csv")
    results = []
    for row in source.itertuples():
        d, lo, hi = difference(row.events_a, row.total_a, row.events_b, row.total_b)
        results.append(
            {
                "endpoint": row.endpoint,
                "comparison": row.comparison,
                "risk_a": row.events_a / row.total_a,
                "risk_b": row.events_b / row.total_b,
                "risk_difference": d,
                "lower95": lo,
                "upper95": hi,
            }
        )
    pd.DataFrame(results).to_csv(
        ROOT / "secondary.csv", index=False, float_format="%.12g"
    )


if __name__ == "__main__":
    main()
