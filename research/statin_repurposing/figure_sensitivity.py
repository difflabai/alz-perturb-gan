"""Check whether reading precision changes the comparison at the central assumption."""

import pandas as pd
from forecast import ROOT

from research.confirmation_drift.score import crps

# Source PDF page 5, Figure 2A embedded image, original resolution 1225 x 1526.
AXIS_ZERO, AXIS_EIGHT = 172, 656
ACTIVE_Y, PLACEBO_Y = 390, 422


def run():
    draws = pd.read_csv(ROOT / "forecasts.csv")
    central = (
        draws[draws.precision_factor == 1]
        .set_index("quantile")
        .drop(columns="precision_factor")
    )
    source = pd.read_csv(ROOT / "earlier.csv").iloc[0]
    target = pd.read_csv(ROOT / "later.csv").iloc[0]
    units_per_pixel = 8 / (AXIS_EIGHT - AXIS_ZERO)
    if round((PLACEBO_Y - ACTIVE_Y) * units_per_pixel, 2) != target.estimate:
        raise ValueError("Registered target disagrees with the figure coordinates")
    rows = []
    for early in (3.0, 3.5, 4.0):
        # With the reported p fixed, both input magnitude and SE scale together.
        scenarios = central * (early / source.estimate)
        for pixel_offset in (
            -4,
            0,
            4,
        ):  # allow each marker to shift two pixels in opposing directions
            observed = (PLACEBO_Y - ACTIVE_Y + pixel_offset) * units_per_pixel
            errors = (scenarios.median() - observed).abs()
            losses = scenarios.apply(
                lambda x, observation=observed: crps(x.to_numpy(), observation)
            )
            rows.append(
                {
                    "earlier_points": early,
                    "target_points": observed,
                    "best_median_error": errors.idxmin(),
                    "best_crps": losses.idxmin(),
                }
            )
    pd.DataFrame(rows).to_csv(
        ROOT / "figure_sensitivity.csv", index=False, float_format="%.12g"
    )


if __name__ == "__main__":
    run()
