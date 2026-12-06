"""Audit the earlier binary fits on the original matched draw streams."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
OLD = ROOT.parent / "regimen_delivery"
sys.path.insert(0, str(OLD))
from train import ARMS, ENDPOINTS, FORMULATION, model_rates


def main():
    audits = []
    results = []
    source = pd.read_csv(OLD / "source.csv").assign(study="source")
    external = pd.read_csv(OLD / "target.csv")
    for ep in ENDPOINTS:
        for setting in FORMULATION["variants"]:
            soft = []
            hard = []
            for seed in FORMULATION["seeds"]:
                captured = []
                model_rates(ep, setting, seed, True, observe=captured.extend)
                x, y = (arr.ravel() for arr in captured)
                midpoint = np.abs((x + y) / 2)
                half_shift = np.abs((x - y) / 2)
                crossed = (x > 0) != (y > 0)
                positive = np.clip((np.stack([x, y]) + 1) / 2, 0, 1)
                soft.append(positive.mean(axis=1))
                hard.append([(x > 0).mean(), (y > 0).mean()])
                audits.append(
                    {
                        "endpoint": ep,
                        "setting": setting,
                        "seed": seed,
                        "pairs": x.size,
                        "classification_changes": int(crossed.sum()),
                        "strict_crossings": int((half_shift > midpoint).sum()),
                        "boundary_ties": int((half_shift == midpoint).sum()),
                        "median_distance_to_zero": np.median(midpoint),
                        "median_half_label_shift": np.median(half_shift),
                        "smallest_margin_minus_shift": np.min(midpoint - half_shift),
                        "pairs_within_0.1_of_zero": int((midpoint <= 0.1).sum()),
                    }
                )
            for method, streams in [("hard", hard), ("soft", soft)]:
                q = np.mean(streams, axis=0)
                for study, group in (
                    pd.concat([source, external])
                    .query("endpoint==@ep")
                    .groupby("study", sort=False)
                ):
                    rows = group.set_index("arm").loc[list(ARMS)]
                    obs = (rows.events / rows.total).to_numpy()
                    results.append(
                        {
                            "endpoint": ep,
                            "setting": setting,
                            "readout": method,
                            "study": study,
                            "simpler": q[0],
                            "reference": q[1],
                            "predicted_difference": q[0] - q[1],
                            "observed_difference": obs[0] - obs[1],
                            "difference_error_pp": 100
                            * abs((q[0] - q[1]) - (obs[0] - obs[1])),
                        }
                    )
    for name, data in [("prior_margins", audits), ("prior_scores", results)]:
        pd.DataFrame(data).to_csv(
            ROOT / (name + ".csv"), index=False, float_format="%.15g"
        )


if __name__ == "__main__":
    main()
