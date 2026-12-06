"""The monotone log-ratio transform must preserve the no-drift median."""

import json
import unittest

import numpy as np
import pandas as pd
from forecast import ROOT, forecast
from scipy.stats import norm


class RelativeEffectTest(unittest.TestCase):
    def test_zero_median_matches_relative_effect_at_every_precision(self):
        quantiles = (np.arange(1000) + 0.5) / 1000
        grids = pd.DataFrame({"quantile": quantiles})
        for method in (
            "unchanged",
            "empirical",
            "predictive_t",
            "primary",
            "challenger",
        ):
            grids[method] = norm.ppf(quantiles)
        design = json.loads((ROOT / "design.json").read_text())
        forecasts = forecast(design, grids)
        by_method = forecasts.pivot(
            index=["baseline_factor", "target_to_index_se"],
            columns="method",
            values="median_benefit",
        )
        np.testing.assert_allclose(
            by_method["relative"], by_method["unchanged"], rtol=0, atol=1e-12
        )


if __name__ == "__main__":
    unittest.main()
