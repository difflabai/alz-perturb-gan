"""Measure the generated positive class and compare forecast and observed prevalence."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from fit_medication import SPEC_FILE, archive
from medication_data import BASE, FOLLOW, MED, outcomes, records, table
from predict_medication import forecasts_frame


def diagnose(cache, write):
    d = outcomes(records(cache, BASE + FOLLOW))
    d = d[d[MED].eq(1)]
    f = forecasts_frame(True)
    rows = []
    spec = json.loads(SPEC_FILE.read_bytes())
    for b in (1, 2, 3):
        test = d[d.block.eq(b)]
        dev = d[~d.block.eq(b)]
        for bal in (False, True):
            for v in spec["variants"]:
                for step in [750, 1500, 3000]:
                    m = ("balanced_" if bal else "") + f"{v}_{step}"
                    scores = f[f.block.eq(b) & f.method.eq(m)].score
                    shares = []
                    for s in spec["seeds"]:
                        with np.load(archive(b, v, s, bal)) as a:
                            sample = (
                                a[f"draws_{step}"][:, -1].astype(float) * a["sd"][-1]
                                + a["mean"][-1]
                            )
                            shares.append(np.mean(sample > 0))
                    rows.append(
                        {
                            "block": b,
                            "method": m,
                            "train_event_rate": dev.success.mean(),
                            "held_event_rate": test.success.mean(),
                            "generated_success_fraction": np.mean(shares),
                            "mean_forecast": scores.mean(),
                            "min_forecast": scores.min(),
                            "max_forecast": scores.max(),
                            "unique_scores": scores.nunique(),
                        }
                    )
    table(pd.DataFrame(rows), "calibration.csv", write)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    diagnose(a.cache, a.write)
