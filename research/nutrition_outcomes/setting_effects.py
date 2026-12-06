"""Reconstruct active-minus-control differences from independent published trials."""

import csv
import math
import sys
from pathlib import Path

from scipy.stats import t

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "local_risk"))
from calibrate import observed_effect


def mean_change(r):
    sizes = [int(r[a + "_n"]) for a in ("active", "control")]
    variances = [
        float(r[a + "_sd"]) ** 2 / n
        for a, n in zip(("active", "control"), sizes, strict=True)
    ]
    variance = sum(variances)
    df = variance**2 / sum(
        v**2 / (n - 1) for v, n in zip(variances, sizes, strict=True)
    )
    diff = float(r["active_value"]) - float(r["control_value"])
    half = t.ppf(0.975, df) * math.sqrt(variance)
    return {"difference": diff, "lower95": diff - half, "upper95": diff + half}


def main():
    results = []
    with (ROOT / "setting_data.csv").open() as stream:
        for r in csv.DictReader(stream):
            if r["measure"] == "proportion":
                values = observed_effect(
                    int(r["active_value"]),
                    int(r["active_n"]),
                    int(r["control_value"]),
                    int(r["control_n"]),
                )
            elif r["measure"] == "mean change":
                values = mean_change(r)
            else:
                raise ValueError("Unknown measure")
            results.append(
                {
                    "trial": r["trial"],
                    "endpoint": r["endpoint"],
                    "unit": r["unit"],
                    **values,
                }
            )
    with (ROOT / "setting_effects.csv").open("w") as stream:
        w = csv.DictWriter(stream, fieldnames=results[0], lineterminator="\n")
        w.writeheader()
        w.writerows(results)


if __name__ == "__main__":
    main()
