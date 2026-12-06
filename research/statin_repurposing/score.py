"""Compare two independent trial contrasts and audit the frozen predictions."""

import json

import numpy as np
import pandas as pd
from forecast import ROOT, Z, oriented

from research.confirmation_drift.score import crps
from research.local_risk.calibrate import observed_effect


def main():
    spec = json.loads((ROOT / "design.json").read_text())
    observed = pd.read_csv(ROOT / "later.csv").iloc[0]
    b, sb = oriented(observed)
    first = pd.read_csv(ROOT / "earlier.csv").iloc[0]
    a, sa = oriented(first)
    events = []
    for item in pd.read_csv(ROOT / "events.csv").itertuples():
        risk = observed_effect(
            item.active_events, item.active_n, item.control_events, item.control_n
        )
        events.append(
            {
                "trial": item.trial,
                "endpoint": item.endpoint,
                "active_risk": item.active_events / item.active_n,
                "control_risk": item.control_events / item.control_n,
                **risk,
            }
        )
    pd.DataFrame(events).to_csv(
        ROOT / "event_differences.csv", index=False, float_format="%.12g"
    )
    rows = []
    for label, estimate, se, record in [
        (first.trial, a, sa, first),
        (observed.trial, b, sb, observed),
        ("later_minus_earlier", b - a, np.hypot(sa, sb), None),
        (
            "common_effect_sensitivity",
            np.average([a, b], weights=1 / np.square([sa, sb])),
            (sa**-2 + sb**-2) ** -0.5,
            None,
        ),
    ]:
        lo, hi = estimate - Z * se, estimate + Z * se
        if record is not None and record.measure == "ratio_ci":
            lo, hi = -np.log(record.upper), -np.log(record.lower)
        row = {
            "contrast": label,
            "benefit": estimate,
            "standard_error": se,
            "lower95": lo,
            "upper95": hi,
        }
        if spec["disease"] != "alz":
            row.update(
                ratio=np.exp(-estimate),
                ratio_lower95=np.exp(-hi),
                ratio_upper95=np.exp(-lo),
            )
        rows.append(row)
    pd.DataFrame(rows).to_csv(ROOT / "contrasts.csv", index=False, float_format="%.12g")
    rows = []
    forecasts = pd.read_csv(ROOT / "forecasts.csv")
    for factor, frame in forecasts.groupby("precision_factor"):
        draws = frame.drop(columns="precision_factor").set_index("quantile")
        for name, values in draws.items():
            x = values.to_numpy()
            low, median, high = np.interp([0.1, 0.5, 0.9], draws.index, x)
            cutoff = spec["benchmark"]
            prob = (x >= cutoff).mean()
            rows.append(
                {
                    "precision_factor": factor,
                    "method": name,
                    "predicted": median,
                    "lo80": low,
                    "hi80": high,
                    "covers": low <= b <= high,
                    "crps": crps(x, b),
                    "absolute_error": abs(median - b),
                    "benchmark_fraction": prob,
                    "benchmark_brier": (prob - int(b >= cutoff)) ** 2,
                }
            )
    scores = pd.DataFrame(rows)
    scores.to_csv(ROOT / "scores.csv", index=False, float_format="%.12g")
    central = scores[scores.precision_factor == 1].set_index("method")
    simple = central.drop(index=["primary", "challenger", "learned_retention"])
    result = {}
    for method in ["primary", "challenger", "learned_retention"]:
        result[method + "_passes"] = bool(
            (
                central.loc[method, ["crps", "absolute_error"]]
                < simple[["crps", "absolute_error"]].min()
            ).all()
        )
    result["target_se_over_forecast"] = (
        sb / pd.read_csv(ROOT / "calibration.csv").iloc[0].predicted_target_se
    )
    result["best_crps"] = central.crps.idxmin()
    result["best_median_error"] = central.absolute_error.idxmin()
    (ROOT / "decision.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
