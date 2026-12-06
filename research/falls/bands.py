"""Calibrate prediction intervals using independent community trials."""

from math import ceil
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent


def main():
    predictions = pd.read_csv(ROOT / "forecasts.csv").set_index("point")
    calibration = pd.read_csv(ROOT / "calibration.csv").set_index("point").active_rate
    if (
        len(calibration) != 6
        or not calibration.index.is_unique
        or not predictions.index.is_unique
    ):
        raise ValueError("invalid trial split")
    rank = ceil(0.8 * (len(calibration) + 1))
    residuals = np.abs(
        np.log(predictions.loc[calibration.index]).sub(np.log(calibration), axis=0)
    )
    radius = residuals.apply(lambda column: sorted(column)[rank - 1])
    inputs = pd.read_csv(ROOT / "reserved_inputs.csv").set_index("point")
    train = pd.read_csv(ROOT / "development.csv")
    rows = []
    for point, forecasts in predictions.drop(calibration.index).iterrows():
        control = np.exp(inputs.loc[point, "proxy"])
        inside = train.proxy.min() <= inputs.loc[point, "proxy"] <= train.proxy.max()
        for method, forecast in forecasts.items():
            low, high = forecast * np.exp([-radius[method], radius[method]])
            # Inputs and reproducibly frozen forecasts have different CSV precisions.
            tolerance = 1e-10 * control
            direction = (
                "fewer"
                if high < control - tolerance
                else "more"
                if low > control + tolerance
                else "unresolved"
            )
            rows.append(
                {
                    "point": point,
                    "method": method,
                    "control": control,
                    "forecast": forecast,
                    "low": low,
                    "high": high,
                    "radius_log": radius[method],
                    "within_training_range": inside,
                    "direction": direction,
                }
            )
    pd.DataFrame(rows).to_csv(ROOT / "bands.csv", index=False, float_format="%.12g")


if __name__ == "__main__":
    main()
