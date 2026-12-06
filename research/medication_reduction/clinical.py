"""Keep randomized clinical results separate from the forecast experiment."""

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "benefit_harm_transfer"))
from compare import difference


def main():
    trial = pd.read_csv(ROOT / "later.csv").set_index("arm")
    raw = [
        int(trial.loc[arm, col])
        for arm in ("reduced", "continued")
        for col in ("events", "total")
    ]
    point, low, high = difference(*raw)
    contrasts = [
        {
            "measure": "documented event risk difference",
            "estimate": point,
            "lower95": low,
            "upper95": high,
        }
    ]
    # Trial-reported absolute survival estimates can incorporate censoring.
    survival = ROOT / "published_risk_difference.csv"
    if survival.is_file():
        contrasts.extend(pd.read_csv(survival).to_dict("records"))
    pd.DataFrame(contrasts).to_csv(
        ROOT / "clinical.csv", index=False, float_format="%.12g"
    )
    rows = [
        {
            "measure": row["measure"],
            "maximum_excess": margin,
            "upper_below_margin": row["upper95"] < margin,
        }
        for row in contrasts
        for margin in [0, 0.02, 0.05, 0.10, 0.15]
    ]
    pd.DataFrame(rows).to_csv(ROOT / "margins.csv", index=False)


if __name__ == "__main__":
    main()
