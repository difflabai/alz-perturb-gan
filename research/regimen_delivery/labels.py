"""Check whether paired generated draws change class when only the arm label changes."""

import numpy as np
import pandas as pd
from train import ENDPOINTS, FORMULATION, ROOT, model_rates


def main():
    rows = []
    for endpoint in ENDPOINTS:
        for setting in FORMULATION["variants"]:
            for seed in FORMULATION["seeds"]:
                captured = []
                model_rates(endpoint, setting, seed, True, observe=captured.extend)
                active, control = (arr.ravel() for arr in captured)
                if active.shape != control.shape or active.size != 4096:
                    raise ValueError("Expected 4,096 paired scores")
                x, y = active > 0, control > 0
                rows.append(
                    {
                        "endpoint": endpoint,
                        "setting": setting,
                        "seed": seed,
                        "draws": active.size,
                        "different_scores": np.count_nonzero(active != control),
                        "positive_only_simpler": np.count_nonzero(x & ~y),
                        "positive_only_reference": np.count_nonzero(y & ~x),
                        "mean_absolute_score_change": np.mean(np.abs(active - control)),
                    }
                )
    pd.DataFrame(rows).to_csv(
        ROOT / "label_checks.csv", index=False, float_format="%.15g"
    )


if __name__ == "__main__":
    main()
