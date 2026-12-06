"""Compare the two randomized active doses directly within FIND, using recorded cases."""

from pathlib import Path

import pandas as pd
from intervals import risk_difference

ROOT = Path(__file__).resolve().parent


def main():
    doses = pd.read_csv(ROOT / "dose_arms.csv").set_index("daily_iu")
    high, low = doses.loc[3200], doses.loc[1600]
    rows = []
    for field in ("all_dementia", "alzheimers"):
        rd, lo, hi = risk_difference(
            int(high[field]), int(high.people), int(low[field]), int(low.people)
        )
        rows.append(
            {
                "outcome": field,
                "higher_dose_cases": high[field],
                "lower_dose_cases": low[field],
                "higher_n": high.people,
                "lower_n": low.people,
                "crude_rd": rd,
                "lower95": lo,
                "upper95": hi,
            }
        )
    pd.DataFrame(rows).to_csv(
        ROOT / "clinical_contrast.csv", index=False, float_format="%.10f"
    )


if __name__ == "__main__":
    main()
