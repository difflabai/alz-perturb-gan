"""Post hoc comparison using the separate first-screen readouts at the retest thresholds."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent


def run():
    rows = pd.read_csv(ROOT / "pairs.csv").merge(
        pd.read_csv(ROOT / "split.csv")[["point", "reserved"]],
        on="point",
        validate="one_to_one",
    )
    train, held = rows[~rows.reserved], rows[rows.reserved]
    features = ["ab42", "ratio", "survival"]
    scaler = StandardScaler().fit(train[features])
    model = Ridge(alpha=1).fit(
        scaler.transform(train[features]), train[["retest_ab42", "retest_ratio"]]
    )
    ab42, ratio = model.predict(scaler.transform(held[features])).T
    scores = held[["point", "target"]].copy()
    scores["aligned_thresholds"] = np.minimum(0.9 - held.ab42, 1 - held.ratio)
    scores["component_ridge"] = np.minimum(0.9 - ab42, 1 - ratio)
    records = []
    for method in ["aligned_thresholds", "component_ridge"]:
        budget = (len(scores) + 4) // 5
        picked = scores.sort_values([method, "point"], ascending=[False, True]).head(
            budget
        )
        records.append(
            {
                "method": method,
                "parents": len(scores),
                "retest_slots": budget,
                "events_found": int((picked.target >= 0).sum()),
                "mae": (scores[method] - scores.target).abs().mean(),
            }
        )
    scores.to_csv(ROOT / "sensitivity_forecasts.csv", index=False, float_format="%.12g")
    pd.DataFrame(records).to_csv(
        ROOT / "sensitivity.csv", index=False, float_format="%.12g"
    )


if __name__ == "__main__":
    run()
