"""Compare duration-scaled predictions with randomized 24- and 52-week decline."""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "risk_readout"))
from calibrate import read, table


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    visits = read(ROOT / "visits.csv")
    frozen = {
        row["method"]: float(row["estimate"])
        for row in read(ROOT.parent / "prospective" / "forecasts.csv")
    }
    final = {
        r["scale"]: float(r["points_decline_averted"])
        for r in visits
        if r["week"] == "76"
    }
    results = []
    for row in visits:
        scale, week = row["scale"], int(row["week"])
        observed = float(row["points_decline_averted"])
        scaled = final[scale] * week / 76
        results.append(
            [
                scale,
                week,
                f"{observed:.2f}",
                f"{scaled:.4f}",
                f"{observed - scaled:.4f}",
                f"{observed / final[scale]:.4f}",
            ]
        )
    table(
        ROOT / "timecourse.csv",
        [
            "scale",
            "week",
            "reported_benefit_points",
            "duration_scaled_76w",
            "reported_minus_scaled",
            "fraction_of_final_benefit",
        ],
        results,
        args.write,
    )
    week52 = next(
        float(r["points_decline_averted"])
        for r in visits
        if r["scale"] == "CDR-SB" and r["week"] == "52"
    )
    table(
        ROOT / "historical_distances.csv",
        ["frozen_target_method", "estimate", "absolute_distance_to_source_week_52"],
        [(name, f"{v:.6f}", f"{abs(v - week52):.6f}") for name, v in frozen.items()],
        args.write,
    )


if __name__ == "__main__":
    main()
