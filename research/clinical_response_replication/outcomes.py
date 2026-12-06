"""Calculate the observed clinical contrasts and the effect of endpoint exclusions."""

import json
import sys
from math import exp, log, sqrt
from pathlib import Path

import pandas as pd
from scipy.stats import norm

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "clinical_decision_transfer"))
from clinical import difference


def main():
    result = []
    for cohort in (0, 1):
        frame = pd.read_csv(ROOT / f"cohort{cohort}.csv").set_index("arm")
        a, na, ra = map(int, frame.loc["active", ["events", "analyzed", "randomized"]])
        b, nb, rb = map(
            int, frame.loc["comparator", ["events", "analyzed", "randomized"]]
        )
        rd, lower, upper = difference(a, na, b, nb)
        rr = (a / na) / (b / nb)
        log_se = sqrt(1 / a - 1 / na + 1 / b - 1 / nb)
        z = norm.ppf(0.975)
        result.append(
            {
                "cohort": cohort,
                "active_rate": a / na,
                "placebo_rate": b / nb,
                "difference": rd,
                "lower95": lower,
                "upper95": upper,
                "risk_ratio": rr,
                "rr_lower95": exp(log(rr) - z * log_se),
                "rr_upper95": exp(log(rr) + z * log_se),
                "active_outside": ra - na,
                "placebo_outside": rb - nb,
                "outside_bounds": [
                    a / ra - (b + rb - nb) / rb,
                    (a + ra - na) / ra - b / rb,
                ],
                "outside_newcombe95_envelope": [
                    difference(a, ra, b + rb - nb, rb)[1],
                    difference(a + ra - na, ra, b, rb)[2],
                ],
            }
        )
    (ROOT / "effects.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
