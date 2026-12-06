"""Tabulate measured candidate curves and the impact of changing the response floor."""

import numpy as np
import pandas as pd
from prepare import DESIGN, DOSES, ROOT, write
from score import first_crossing


def main():
    data = pd.read_csv(ROOT / "curves.csv").merge(
        pd.read_csv(ROOT / "split.csv")[["point", "focal", "reserved", "complete"]],
        on="point",
        validate="one_to_one",
    )
    cases = data[data.focal]
    if not cases.reserved.all():
        raise ValueError("case leaked into development")
    thresholds = [-25, -30, -35] if DESIGN["project"] == "alz" else [-0.8, -1, -1.2]
    details = []
    sensitivity = []
    for row in cases.itertuples():
        for prefix, endpoint in (
            [("r", "neurite length"), ("c", "neuron count")]
            if DESIGN["project"] == "alz"
            else [("r", "relative abundance")]
        ):
            y = np.array([getattr(row, f"{prefix}{i}") for i in range(7)])
            for i, dose in enumerate(DOSES):
                details.append(
                    {
                        "name": row.name,
                        "point": row.point,
                        "endpoint": endpoint,
                        "dose_uM": dose,
                        "observed": y[i],
                        "anchor": i % 2 == 0,
                        "n_series": row.n_series,
                    }
                )
            for t in thresholds:
                idx = first_crossing(y <= t) if np.isfinite(y).all() else None
                sensitivity.append(
                    {
                        "name": row.name,
                        "endpoint": endpoint,
                        "floor": t,
                        "complete": bool(row.complete),
                        "observed_sustained": idx >= 0 if idx is not None else None,
                        "first_uM": DOSES[idx]
                        if idx is not None and idx >= 0
                        else None,
                    }
                )
    write(pd.DataFrame(details), ROOT / "case_curves.csv")
    write(pd.DataFrame(sensitivity), ROOT / "case_sensitivity.csv")


if __name__ == "__main__":
    main()
