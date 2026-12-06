"""Score frozen forecasts against the independent trials on the original endpoints."""

import json
from math import exp, hypot
from pathlib import Path

import pandas as pd

from effect import Z, effect

ROOT = Path(__file__).resolve().parent


def main():
    targets = json.loads((ROOT / "later.json").read_text())
    forecasts = pd.read_csv(ROOT / "forecasts.csv")
    anchors = {
        r["endpoint"]: r for r in json.loads((ROOT / "anchors.json").read_text())
    }
    if {r["endpoint"] for r in targets} != set(anchors):
        raise ValueError("mismatched target endpoints")
    scored, shifts = [], []
    for row in targets:
        endpoint, kind = row["endpoint"], row["kind"]
        anchor = anchors[endpoint]
        if anchor["trial"] == row["trial"] or anchor["kind"] != kind:
            raise ValueError("expected a different trial with the same endpoint")
        earlier, se_first, _, _ = effect(anchor)
        observed, se, low, high = effect(row)
        shift = observed - earlier
        width = Z * hypot(se, se_first)
        native = (lambda v: exp(-v)) if kind in ("risk", "rate") else float
        shifts.append(
            dict(
                trial=row["trial"],
                endpoint=endpoint,
                earlier=earlier,
                benefit=observed,
                lower_95=low,
                upper_95=high,
                native_effect=native(observed),
                change_in_benefit=shift,
                shift_lower_95=shift - width,
                shift_upper_95=shift + width,
            )
        )
        for f in forecasts.loc[forecasts.endpoint == endpoint].itertuples():
            v = f.forecast_benefit
            scored.append(
                dict(
                    trial=row["trial"],
                    endpoint=endpoint,
                    method=f.method,
                    forecast_native=native(v),
                    observed_native=native(observed),
                    signed_error=v - observed,
                    absolute_error=abs(v - observed),
                    historical_reference=f.method == f.historical_reference,
                )
            )
    for file, rows in [("scored", scored), ("shifts", shifts)]:
        pd.DataFrame(rows).to_csv(
            ROOT / f"{file}.csv", index=False, float_format="%.10g"
        )


if __name__ == "__main__":
    main()
