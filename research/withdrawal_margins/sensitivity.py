"""Propagate the rounding of the AWARE trial's reported P value through the forecast."""

import json
import numpy as np
import pandas as pd
from scipy.stats import norm
from evaluate import ROOT, audit, measurements
from project import predict_queries


def main():
    anchor = json.loads((ROOT / "anchor.json").read_text())
    design = json.loads((ROOT / "design.json").read_text())
    observed, se = measurements(json.loads((ROOT / "observed.json").read_text()))
    reported = anchor["p_two_sided"]
    probabilities = np.array([reported - 0.005, reported, reported + 0.005])
    z = norm.isf(probabilities / 2)
    queries = pd.DataFrame(
        dict(
            key=["lower", "printed", "upper"],
            x=z,
            unit=anchor["estimate"] / z,
            panel="rounding",
        )
    )
    table = predict_queries(queries)
    rows = []
    for p, key in zip(probabilities, queries.key):
        for r in table.loc[table.panel.eq("rounding") & table.key.eq(key)].itertuples():
            center = r.unit * r.audit_prediction
            result = audit(
                observed,
                se,
                center,
                min(design["primary_cap"], (se / r.unit) ** 2),
                design["primary_margin"],
            )
            rows.append(
                dict(
                    method=r.method,
                    p_two_sided=p,
                    historical_se=r.unit,
                    center=center,
                    eligible=r.eligible,
                    **result,
                )
            )
    pd.DataFrame(rows).to_csv(
        ROOT / "sensitivity.csv", index=False, float_format="%.12g"
    )


if __name__ == "__main__":
    main()
