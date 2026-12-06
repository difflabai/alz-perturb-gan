"""Assess sensitivity to coarsening each seven-category global instrument."""

import numpy as np
import pandas as pd
from analyze import ARMS, ROOT, bound_records, write

from model import observed_rows

rows = []
for trial, frame in pd.read_csv(ROOT / "trials.csv").groupby("trial", sort=False):
    frame = frame.set_index("arm").loc[list(ARMS)].reset_index()
    ns = observed_rows(
        frame.drop(columns=["trial", "role", "imputed_lowest"])
    ).to_numpy()
    coarse = np.column_stack([ns[:, :3].sum(axis=1), ns[:, 3], ns[:, 4:].sum(axis=1)])
    rows.extend(
        bound_records(trial, "worse_unchanged_improved", coarse, coarse.sum(axis=1))
    )
write("coarse_bounds", rows)
