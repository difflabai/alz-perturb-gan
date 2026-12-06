"""Check frozen models separately in the disjoint randomized antiplatelet strata."""

from pathlib import Path

import pandas as pd
from scipy.special import expit, logit

from score import METHODS

ROOT = Path(__file__).resolve().parent


def main():
    predictions = pd.read_csv(ROOT / "forecasts.csv")
    observed = predictions.merge(
        pd.read_csv(ROOT / "external.csv"), on=["term", "system"], validate="one_to_one"
    )
    summaries = []
    for stratum, prefixes in [
        ("pooled", ["asp", "clop"]),
        ("aspirin/dipyridamole", ["asp"]),
        ("clopidogrel", ["clop"]),
    ]:
        cols = {
            k: sum(observed[p + "_" + k] for p in prefixes)
            for k in ("active", "active_n", "control", "control_n")
        }
        actual = cols["active"] / cols["active_n"]
        for calibration, control in [
            ("half_count", (cols["control"] + 0.5) / (cols["control_n"] + 1)),
            ("observed_control", cols["control"] / cols["control_n"]),
        ]:
            null_error = abs(control - actual) * 1000
            for method in METHODS:
                forecast = expit(logit(control) + observed[method])
                error = abs(forecast - actual) * 1000
                difference = error - null_error
                omit_one = (difference.sum() - difference) / (len(difference) - 1)
                summaries.append(
                    dict(
                        stratum=stratum,
                        placebo_risk=calibration,
                        method=method,
                        terms=len(error),
                        mae_per_1000=error.mean(),
                        mae_minus_no_effect=difference.mean(),
                        improved_terms=int((difference < -1e-10).sum()),
                        worse_terms=int((difference > 1e-10).sum()),
                        leave_one_term_min=omit_one.min(),
                        leave_one_term_max=omit_one.max(),
                    )
                )
    pd.DataFrame(summaries).to_csv(
        ROOT / "sensitivity.csv", index=False, float_format="%.10g"
    )


if __name__ == "__main__":
    main()
